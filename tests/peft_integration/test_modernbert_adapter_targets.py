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

import unittest

from transformers import ModernBertConfig, ModernBertDecoderConfig, ModernBertDecoderModel, ModernBertModel
from transformers.testing_utils import require_peft, require_torch


@require_torch
@require_peft
class ModernBertAdapterTargetTest(unittest.TestCase):
    def test_add_adapter_resolves_legacy_mlp_names(self):
        from peft import LoraConfig

        config = ModernBertConfig(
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
        attention = {"attn.Wqkv", "attn.Wo"}
        all_projections = attention | {"mlp.gate_up_proj", "mlp.down_proj"}
        for targets, expected in (
            (["Wqkv", "Wo", "Wi"], all_projections),
            (["Wqkv", "attn.Wo", "gate_up_proj", "down_proj"], all_projections),
            (["attn.Wqkv", "attn.Wo"], attention),
            (["mlp.Wo"], {"mlp.down_proj"}),
        ):
            with self.subTest(targets=targets):
                model = ModernBertModel(config)
                model.add_adapter(LoraConfig(r=4, target_modules=targets))
                actual = {name for name, module in model.named_modules() if hasattr(module, "lora_A")}
                self.assertEqual(
                    actual,
                    {f"layers.{i}.{name}" for i in range(config.num_hidden_layers) for name in expected},
                )

    def test_decoder_add_adapter_resolves_legacy_mlp_names(self):
        from peft import LoraConfig

        config = ModernBertDecoderConfig(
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
        model = ModernBertDecoderModel(config)
        model.add_adapter(LoraConfig(r=4, target_modules=["Wo", "Wi"]))
        actual = {name for name, module in model.named_modules() if hasattr(module, "lora_A")}
        expected = {"attn.Wo", "mlp.gate_up_proj", "mlp.down_proj"}
        self.assertEqual(actual, {f"layers.{i}.{name}" for i in range(config.num_hidden_layers) for name in expected})
