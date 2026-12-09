# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os


from hcu_sglang.utils.detection import is_hcu


def after_process(result, method, layer):
    if is_hcu() and getattr(layer, "bias", None) is None and os.environ.get("WEIGHT_CACHE") != "daemon":
        from hcu_sglang.models.deepseek.current_v4.hcu_backend.bf16_fp32 import prepare_hcu_nn_weight
        prepare_hcu_nn_weight(getattr(layer, "weight", None), refresh=True)
    return result


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    owner = "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod"
    HookRegistry.register(owner + ".process_weights_after_loading", after_process, HookType.AFTER)
