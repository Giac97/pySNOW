import sys

from snow.gui import main

if __name__ == "__main__":      # guard: batch processing starts worker processes that import the main module
    sys.exit(main())
