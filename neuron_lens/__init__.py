"""neuron-lens: a catalog of what every MLP neuron and attention head of an LLM means, read through lenses."""
import os

from huggingface_hub import constants as _hub

# Hub transfers over plain HTTP, not xet: on GPU boxes xet's client stalled at ~100 KB/s (one 117 MB lens file sat
# at 0 bytes for half an hour, a lock-holder for the stage that needed it) where HTTP ran at 20+ MB/s. huggingface_hub
# reads the flag when it decides, so this holds whatever was imported first; HF_HUB_DISABLE_XET=0 turns xet back on.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
_hub.HF_HUB_DISABLE_XET = os.environ["HF_HUB_DISABLE_XET"].upper() in _hub.ENV_VARS_TRUE_VALUES

from neuron_lens.models import daughter as _daughter  # noqa: E402,F401  (registers Daughter with transformers' Auto classes)
from neuron_lens.models import olmicro as _olmicro  # noqa: E402,F401  (registers Olmicro with transformers' Auto classes)
from neuron_lens.models import sprout as _sprout  # noqa: E402,F401  (registers Sprout 1.1 with transformers' Auto classes)
