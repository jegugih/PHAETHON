""" resolves HELIOS-EOS files relative to the current directory or HELIOS_DIR """
import os


HELIOS_DIR = os.path.abspath(os.path.expanduser(os.environ.get("HELIOS_DIR", "~/helios_eos")))


def resolve_path(path):
    """ returns the absolute path of a path given as absolute, or relative to the working directory or HELIOS_DIR """
    path = os.path.expanduser(path)
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(HELIOS_DIR, path)


def convert_to_stored_path(path):
    """ returns a path as a model keeps it: absolute, or relative to HELIOS_DIR if it is found only there """
    path = os.path.expanduser(path)
    return os.path.abspath(path) if os.path.isabs(path) or os.path.exists(path) else path
