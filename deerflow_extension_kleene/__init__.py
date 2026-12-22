# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

from deerflow_extension_api import extension


@extension(api="0.2.0", name="kleene")
def install(registry, config):
    """Register this extension's contributions."""
