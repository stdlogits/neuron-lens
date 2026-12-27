"""Local Hugging Face custom model registrations (Olmicro, Daughter) alongside external ``sprout-lm[hf]``."""
from neuron_lens.models.custom import olmicro as _olmicro  # noqa: F401
from neuron_lens.models.custom.daughter import modeling as _daughter  # noqa: F401
