UV ?= uv
PYTHON_VERSION ?= 3.14

.PHONY: install setup-native

install:
	$(UV) sync --python $(PYTHON_VERSION) --extra dev
	$(UV) run --python $(PYTHON_VERSION) python -c "import sys; v=sys.version_info; assert (v.major, v.minor)==(3,14), sys.version; print(sys.executable); print(sys.version)"
	PYTHON_VERSION=$(PYTHON_VERSION) UV=$(UV) bash scripts/setup_native.sh

setup-native:
	PYTHON_VERSION=$(PYTHON_VERSION) UV=$(UV) bash scripts/setup_native.sh
