# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# limitations under the License.

import copy
import tempfile
import unittest

from transformers import ModernBertConfig, ModernBertDecoderConfig, ModernBertDecoderModel, ModernBertModel
from transformers.testing_utils import require_peft, require_torch


@require_torch
class ModernBertAdapterTargetTest(unittest.TestCase):
    def _model_variants(self):
        for model_class, config_class, attention_targets in (
            (ModernBertModel, ModernBertConfig, ["Wqkv", "Wo"]),
            (ModernBertDecoderModel, ModernBertDecoderConfig, ["q_proj", "k_proj", "v_proj", "Wo"]),
        ):
            config = config_class(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                max_position_embeddings=128,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                cls_token_id=1,
                sep_token_id=2,
            )
            yield model_class, config, attention_targets

    def _assert_lora_targets(self, model, expected):
        actual = {name for name, module in model.named_modules() if hasattr(module, "lora_A")}
        self.assertEqual(
            actual, {f"layers.{i}.{name}" for i in range(model.config.num_hidden_layers) for name in expected}
        )

    @require_peft
    def test_legacy_targets_in_both_apis(self):
        from peft import LoraConfig, get_peft_model

        for model_class, config, attention_targets in self._model_variants():
            attention = {f"attn.{name}" for name in attention_targets}
            for targets, exclude, expected in (
                ([*attention_targets, "Wi"], None, attention | {"mlp.Wi", "mlp.Wo"}),
                (sorted(attention), None, attention),
                (["mlp.Wo"], None, {"mlp.Wo"}),
                (r"(?i).*\.mlp\.wi$", None, {"mlp.Wi"}),
                ([*attention_targets, "Wi"], r"(?i).*\.mlp\.wo$", attention | {"mlp.Wi"}),
            ):
                for direct in (False, True):
                    with self.subTest(
                        model=model_class.__name__, targets=targets, exclude=exclude, direct_peft=direct
                    ):
                        model = model_class(config)
                        lora_config = LoraConfig(r=4, target_modules=targets, exclude_modules=exclude)
                        if direct:
                            model = get_peft_model(model, lora_config).get_base_model()
                        else:
                            model.add_adapter(lora_config)
                        self._assert_lora_targets(model, expected)

    @require_peft
    def test_legacy_checkpoint_loads_in_both_apis(self):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model

        for model_class, config, attention_targets in self._model_variants():
            with self.subTest(model=model_class.__name__):
                base_model = model_class(config).eval()
                expected = {f"attn.{name}" for name in attention_targets} | {"mlp.Wi", "mlp.Wo"}
                original = get_peft_model(
                    copy.deepcopy(base_model),
                    LoraConfig(r=4, target_modules=[*attention_targets, "Wi"], init_lora_weights=False),
                ).eval()
                self._assert_lora_targets(original.get_base_model(), expected)
                input_ids = torch.tensor([[1, 4, 6, 2]])
                with tempfile.TemporaryDirectory() as path, torch.no_grad():
                    expected_hidden_states = original(input_ids=input_ids).last_hidden_state
                    original.save_pretrained(path)
                    direct = PeftModel.from_pretrained(
                        copy.deepcopy(base_model), path, strict_adapter_check="error"
                    ).eval()
                    integrated = copy.deepcopy(base_model)
                    integrated.load_adapter(path, adapter_name="default")
                    for model in (direct.get_base_model(), integrated):
                        self._assert_lora_targets(model, expected)
                        for name, module in model.named_modules():
                            if hasattr(module, "lora_A"):
                                source = original.get_base_model().get_submodule(name)
                                for field in ("lora_A", "lora_B"):
                                    torch.testing.assert_close(
                                        getattr(module, field)["default"].weight,
                                        getattr(source, field)["default"].weight,
                                        rtol=0,
                                        atol=0,
                                    )
                        torch.testing.assert_close(
                            model(input_ids=input_ids).last_hidden_state, expected_hidden_states, rtol=0, atol=0
                        )

    def test_stateful_activation_keeps_legacy_checkpoint_keys(self):
        import torch

        for model_class, config, _ in self._model_variants():
            with self.subTest(model=model_class.__name__), tempfile.TemporaryDirectory() as path, torch.no_grad():
                config.hidden_activation = "prelu"
                model = model_class(config).eval()
                for i, layer in enumerate(model.layers):
                    self.assertEqual(
                        list(dict(layer.mlp.named_parameters())),
                        ["Wi.weight", "act.weight", "Wo.weight"],
                    )
                    layer.mlp.act.weight.fill_(0.6 + i * 0.1)
                input_ids = torch.tensor([[1, 4, 6, 2]])
                expected = model(input_ids=input_ids).last_hidden_state
                model.save_pretrained(path)
                loaded, info = model_class.from_pretrained(path, output_loading_info=True)
                self.assertFalse(info["missing_keys"])
                self.assertFalse(info["unexpected_keys"])
                for original, reloaded in zip(model.layers, loaded.layers):
                    torch.testing.assert_close(reloaded.mlp.act.weight, original.mlp.act.weight, rtol=0, atol=0)
                torch.testing.assert_close(loaded(input_ids=input_ids).last_hidden_state, expected, rtol=0, atol=0)
