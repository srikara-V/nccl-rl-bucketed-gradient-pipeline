//go:build linux && cgo && nccl

// Package nccl implements a single-process, multi-GPU pipeline reducer.
package nccl

/*
#cgo LDFLAGS: -lnccl -lcudart
#include "native.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// Reducer owns one NCCL communicator rank and one CUDA stream per device.
// Use New for construction and Close when the trainer has stopped.
type Reducer struct {
	mu    sync.Mutex
	state *C.pipeline_nccl
	ranks int
}

func New(devices []int) (*Reducer, error) {
	if len(devices) == 0 {
		return nil, errors.New("at least one CUDA device is required")
	}
	ids := make([]C.int, len(devices))
	seen := make(map[int]bool)
	for i, device := range devices {
		if device < 0 || int(C.int(device)) != device || seen[device] {
			return nil, fmt.Errorf("invalid or duplicate CUDA device %d", device)
		}
		seen[device] = true
		ids[i] = C.int(device)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var state *C.pipeline_nccl
	if message := C.pipeline_open(&state, C.int(len(ids)), &ids[0]); message != nil {
		return nil, errors.New(C.GoString(message))
	}
	return &Reducer{state: state, ranks: len(ids)}, nil
}

func (r *Reducer) Sum(ctx context.Context, ranks [][]float32) ([]float32, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state == nil {
		return nil, errors.New("NCCL reducer is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(ranks) != r.ranks || len(ranks[0]) == 0 {
		return nil, errors.New("NCCL rank count or bucket size mismatch")
	}
	count := len(ranks[0])
	for _, input := range ranks {
		if len(input) != count {
			return nil, errors.New("NCCL rank buffer size mismatch")
		}
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	for i, input := range ranks {
		message := C.pipeline_upload(r.state, C.int(i), C.size_t(count), (*C.float)(unsafe.Pointer(&input[0])))
		if message != nil {
			return nil, r.fail(message)
		}
	}
	sum := make([]float32, count)
	if message := C.pipeline_sum(r.state, C.size_t(count), (*C.float)(unsafe.Pointer(&sum[0]))); message != nil {
		return nil, r.fail(message)
	}
	return sum, ctx.Err()
}

func (r *Reducer) fail(message *C.char) error {
	err := errors.New(C.GoString(message))
	C.pipeline_close(r.state, 1)
	r.state = nil
	return err
}

func (r *Reducer) Close() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != nil {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		C.pipeline_close(r.state, 0)
		r.state = nil
	}
}
