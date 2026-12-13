import torch
from spikingjelly.activation_based import neuron, functional
from src.model.lorafb_snet import ConvRecurrentContainer


class FeedbackStabilityMonitor:
    """
    Logs fusion norms and LIF spike rates during a single diagnostic pass
    (e.g., on batch 0 at the start or end of each epoch).
    """
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self._reset_stats()
        self._register_hooks()

    def _reset_stats(self):
        self.stats = {
            "orig_fusion_norm": [],
            "fb_fusion_norm": [],
            "fb_to_orig_ratio": [],
            "fused_norm": [],
            "stage_out_norm": [],
            "container_sn_rate": [],
            "feedback_sn_rate": [],
        }

    def _register_hooks(self):
        # 1. Hook ConvRecurrentContainer to measure fusion norms & container LIF firing rate
        for name, module in self.model.named_modules():
            if isinstance(module, ConvRecurrentContainer):
                self.hooks.append(
                    module.sn.register_forward_hook(self._make_sn_hook("container_sn_rate"))
                )
                if module.feedback_pwconv is not None:
                    self.hooks.append(
                        module.register_forward_hook(self._make_container_hook(name))
                    )

        # 2. Hook LIFNodes inside feedback_modules to track feedback firing rate
        if hasattr(self.model, "feedback_modules"):
            for _, m in self.model.feedback_modules.named_modules():
                if isinstance(m, neuron.BaseNode):
                    self.hooks.append(
                        m.register_forward_hook(self._make_sn_hook("feedback_sn_rate"))
                    )

    def _make_sn_hook(self, bucket_name):
        def hook(module, inputs, output):
            # For LIFNode, output is spikes (0/1); mean gives firing rate
            with torch.no_grad():
                rate = output.detach().float().mean().item()
                self.stats[bucket_name].append(rate)
        return hook

    def _make_container_hook(self, container_name):
        def hook(module, inputs, output):
            # inputs[0] is x_t; external_feedback is inputs[1] if passed positionally
            x = inputs[0]
            ext_fb = inputs[1] if len(inputs) > 1 else None
            with torch.no_grad():
                # Recompute y_prev / recurrent the same way single_step_forward does
                y_prev = module.y
                if y_prev is None:
                    if module.dwconv is None:
                        y_prev = torch.zeros(
                            x.size(0), module.sub_module_out_channels, x.size(2), x.size(3),
                            device=x.device, dtype=x.dtype
                        )
                    else:
                        h = (x.size(2) + 2 - (3 - 1) - 1) // 2 + 1
                        w = (x.size(3) + 2 - (3 - 1) - 1) // 2 + 1
                        y_prev = torch.zeros(
                            x.size(0), module.sub_module_out_channels, h, w,
                            device=x.device, dtype=x.dtype
                        )

                if module.dwconv is None:
                    recurrent = y_prev
                else:
                    recurrent = module.sn1(module.bn1(module.dwconv(y_prev)))

                orig_fusion = module.bn(module.pwconv(torch.cat([x, recurrent], dim=1)))

                if ext_fb is None:
                    ext_fb = x.new_zeros(
                        x.size(0), module.external_feedback_channels, x.size(2), x.size(3)
                    )
                fb_fusion = module.feedback_bn(module.feedback_pwconv(ext_fb))
                fused = orig_fusion + fb_fusion

                orig_n = orig_fusion.float().norm().item()
                fb_n = fb_fusion.float().norm().item()
                ratio = fb_n / (orig_n + 1e-8)

                self.stats["orig_fusion_norm"].append(orig_n)
                self.stats["fb_fusion_norm"].append(fb_n)
                self.stats["fb_to_orig_ratio"].append(ratio)
                self.stats["fused_norm"].append(fused.float().norm().item())
                self.stats["stage_out_norm"].append(output.detach().float().norm().item())
        return hook

    @torch.no_grad()
    def measure_batch(self, clips_t_b_c_h_w):
        """
        Runs a single forward pass on a (T, B, C, H, W) tensor and returns epoch-ready averages.
        Remember to call functional.reset_net(model) before and after!
        """
        
        self._reset_stats()
        functional.reset_net(self.model)
        _ = self.model(clips_t_b_c_h_w)
        functional.reset_net(self.model)

        summary = {}
        for k, vals in self.stats.items():
            summary[k] = float(sum(vals) / len(vals)) if len(vals) > 0 else 0.0
        return summary

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()