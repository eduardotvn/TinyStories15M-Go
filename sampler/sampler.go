package sampler

import (
	"math/rand"
	"supertinyllm-go/tensor"
	"time"
)

type Sampler struct {
	Temperature float32
	TopP        float32
	Rand        *rand.Rand
}

func NewSampler(temperature, topP float32) *Sampler {
	return &Sampler{
		Temperature: temperature,
		TopP:        topP,
		Rand:        rand.New(rand.NewSource(time.Now().UnixNano())),
	}
}

func (s *Sampler) Sample(logits *tensor.Tensor) int {
	if s.Temperature == 0.0 {
		maxI := 0
		maxP := logits.Data[0]
		for i := 1; i < logits.Size; i++ {
			if logits.Data[i] > maxP {
				maxP = logits.Data[i]
				maxI = i
			}
		}
		return maxI
	}

	for i := 0; i < logits.Size; i++ {
		logits.Data[i] /= s.Temperature
	}

	logits.SoftmaxRows()

	coin := s.Rand.Float32()
	var cdf float32 = 0.0

	for i := 0; i < logits.Size; i++ {
		cdf += logits.Data[i]
		if coin < cdf {
			return i
		}
	}

	return logits.Size - 1
}
