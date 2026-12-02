# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Built-in TorchAO training formats, one module per format.

Adding a format means adding one module here that assigns
``FORMAT = register_torchao_format(TorchAOFormat(...))``; nothing else changes.

Contract for a format module: module scope may import only the standard library,
``torchao_formats`` and ``DeepSpeedConfigError``. TorchAO, ``torch`` and accelerator
lookups stay inside ``build_recipe`` so that discovery never imports a backend into a
CPU-only install.
"""

from importlib import import_module
from pkgutil import iter_modules


def _discover_formats():
    for module in iter_modules(__path__):
        if not module.name.startswith("_"):
            import_module(f"{__name__}.{module.name}")


_discover_formats()
