# Vendored from weaver-core 0.5.5 (79f4316), weaver/utils/import_tools.py
# MIT License, Copyright (c) 2020 Huilin Qu. https://github.com/hqucms/weaver-core
# Only import paths are changed (weaver -> beaver); keep in sync with upstream.

from importlib.util import spec_from_file_location, module_from_spec


def import_module(path, name="_mod"):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
