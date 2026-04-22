from importlib.metadata import PackageNotFoundError
from importlib.metadata import metadata as importlib_metadata

try:
    metadata = importlib_metadata("deepinv")
except PackageNotFoundError:
    metadata = {
        "Name": "deepinv",
        "Summary": "Vendored deepinv subset",
        "Version": "0.0-local",
        "Author": "local",
        "License": "BSD-3-Clause",
        "Project-URL": "https://github.com/deepinv/deepinv",
    }

__title__ = metadata["Name"]
__summary__ = metadata["Summary"]
__version__ = metadata["Version"]
__author__ = metadata["Author"]
__license__ = metadata.get("License", metadata.get("License-Expression", "BSD-3-Clause"))
__url__ = metadata["Project-URL"]

__all__ = [
    "__title__",
    "__summary__",
    "__version__",
    "__author__",
    "__license__",
    "__url__",
]
