#ifndef PIPELINE_NATIVE_H
#define PIPELINE_NATIVE_H
#include <stddef.h>

typedef struct pipeline_nccl pipeline_nccl;
const char *pipeline_open(pipeline_nccl **out, int ranks, const int *devices);
const char *pipeline_upload(pipeline_nccl *state, int rank, size_t count, const float *input);
const char *pipeline_sum(pipeline_nccl *state, size_t count, float *output);
void pipeline_close(pipeline_nccl *state, int abort_comms);
#endif
