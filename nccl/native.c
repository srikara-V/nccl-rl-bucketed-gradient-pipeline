//go:build linux && cgo && nccl

#include "native.h"
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <stdlib.h>

typedef struct {
    int device;
    cudaStream_t stream;
    void *buffer;
    size_t capacity;
} learner;

struct pipeline_nccl {
    int ranks;
    ncclComm_t *comms;
    learner *learners;
};

#define CUDA(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) return cudaGetErrorString(status); \
} while (0)

static ncclResult_t finalize_all(pipeline_nccl *state) {
    ncclResult_t result = ncclGroupStart();
    if (result != ncclSuccess) return result;
    for (int i = 0; i < state->ranks; ++i) {
        result = ncclCommFinalize(state->comms[i]);
        if (result != ncclSuccess) break;
    }
    ncclResult_t end = ncclGroupEnd();
    return result == ncclSuccess ? end : result;
}

void pipeline_close(pipeline_nccl *state, int abort_comms) {
    if (!abort_comms) abort_comms = finalize_all(state) != ncclSuccess;
    for (int i = 0; i < state->ranks; ++i) {
        cudaSetDevice(state->learners[i].device);
        if (state->comms[i]) {
            if (abort_comms) ncclCommAbort(state->comms[i]);
            else ncclCommDestroy(state->comms[i]);
        }
    }
    for (int i = 0; i < state->ranks; ++i) {
        learner *rank = &state->learners[i];
        cudaSetDevice(rank->device);
        if (rank->stream) cudaStreamDestroy(rank->stream);
        if (rank->buffer) cudaFree(rank->buffer);
    }
    free(state->learners);
    free(state->comms);
    free(state);
}

const char *pipeline_open(pipeline_nccl **out, int ranks, const int *devices) {
    pipeline_nccl *state = calloc(1, sizeof(*state));
    if (!state) return "allocate NCCL state";
    state->ranks = ranks;
    state->comms = calloc(ranks, sizeof(*state->comms));
    state->learners = calloc(ranks, sizeof(*state->learners));
    if (!state->comms || !state->learners) {
        free(state->learners);
        free(state->comms);
        free(state);
        return "allocate NCCL ranks";
    }
    for (int i = 0; i < ranks; ++i) state->learners[i].device = devices[i];

    ncclResult_t result = ncclCommInitAll(state->comms, ranks, devices);
    if (result != ncclSuccess) {
        pipeline_close(state, 1);
        return ncclGetErrorString(result);
    }
    for (int i = 0; i < ranks; ++i) {
        learner *rank = &state->learners[i];
        cudaError_t status = cudaSetDevice(rank->device);
        if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&rank->stream, cudaStreamNonBlocking);
        if (status != cudaSuccess) {
            pipeline_close(state, 1);
            return cudaGetErrorString(status);
        }
    }
    *out = state;
    return NULL;
}

const char *pipeline_upload(pipeline_nccl *state, int index, size_t count, const float *input) {
    learner *rank = &state->learners[index];
    size_t bytes = count * sizeof(float);
    CUDA(cudaSetDevice(rank->device));
    if (rank->capacity < count) {
        if (rank->buffer) {
            CUDA(cudaFree(rank->buffer));
            rank->buffer = NULL;
        }
        CUDA(cudaMalloc(&rank->buffer, bytes));
        rank->capacity = count;
    }
    CUDA(cudaMemcpy(rank->buffer, input, bytes, cudaMemcpyHostToDevice));
    // Finish the upload on the default stream before NCCL uses a nonblocking stream.
    CUDA(cudaStreamSynchronize(NULL));
    return NULL;
}

const char *pipeline_sum(pipeline_nccl *state, size_t count, float *output) {
    ncclResult_t result = ncclGroupStart();
    if (result != ncclSuccess) return ncclGetErrorString(result);
    for (int i = 0; i < state->ranks; ++i) {
        learner *rank = &state->learners[i];
        result = ncclAllReduce(rank->buffer, rank->buffer, count, ncclFloat32,
                               ncclSum, state->comms[i], rank->stream);
        if (result != ncclSuccess) break;
    }
    ncclResult_t end = ncclGroupEnd();
    if (result != ncclSuccess) return ncclGetErrorString(result);
    if (end != ncclSuccess) return ncclGetErrorString(end);

    for (int i = 0; i < state->ranks; ++i) {
        learner *rank = &state->learners[i];
        CUDA(cudaSetDevice(rank->device));
        CUDA(cudaStreamSynchronize(rank->stream));
    }
    learner *root = &state->learners[0];
    CUDA(cudaSetDevice(root->device));
    CUDA(cudaMemcpy(output, root->buffer, count * sizeof(float), cudaMemcpyDeviceToHost));
    return NULL;
}
