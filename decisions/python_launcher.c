// Embed Python in the named executable so macOS displays laya / needle for the actual model process.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*python_main_fn)(int, char **);

int main(int argc, char **argv) {
    const char *library = getenv("DECISIONS_PYTHON_LIBRARY");
    const char *python = getenv("DECISIONS_PYTHON_EXECUTABLE");
    if (!library || !python) {
        fprintf(stderr, "Start this binary with scripts/run_decision_api.sh laya|needle\n");
        return 2;
    }
    void *handle = dlopen(library, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        fprintf(stderr, "Cannot load Python: %s\n", dlerror());
        return 1;
    }
    python_main_fn python_main = (python_main_fn)dlsym(handle, "Py_BytesMain");
    if (!python_main) {
        fprintf(stderr, "Cannot find Py_BytesMain: %s\n", dlerror());
        return 1;
    }
    // Python's standard entry point recognizes the venv from this program path.
    argv[0] = (char *)python;
    return python_main(argc, argv);
}
