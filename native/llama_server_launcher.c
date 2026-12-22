#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#ifndef DATALAB_GGML_LIB_DIR
#error "DATALAB_GGML_LIB_DIR must be defined at compile time"
#endif

#ifndef LLAMA_SERVER_BIN
#define LLAMA_SERVER_BIN "/opt/homebrew/bin/llama-server"
#endif

int main(int argc, char ** argv) {
    (void)argc;
    setenv("DYLD_LIBRARY_PATH", DATALAB_GGML_LIB_DIR, 1);
    setenv("MallocLargeCache", "0", 1);
    argv[0] = (char *)LLAMA_SERVER_BIN;
    execv(LLAMA_SERVER_BIN, argv);
    perror("execv llama-server failed");
    return 127;
}
