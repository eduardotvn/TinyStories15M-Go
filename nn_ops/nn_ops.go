package nn_ops

import (
	"math"
	"supertinyllm-go/tensor"
)

func RMSNorm(out, in, weight *tensor.Tensor, eps float32) {
	rows := 1
	dimensions := in.Shape[0]

	if in.NDim == 2 {
		rows = in.Shape[0]
		dimensions = in.Shape[1]
	} else if in.NDim > 2 {
		panic("Error: RMSNorm supports only 1D or 2D tensors")
	}

	for i := 0; i < rows; i++ {
		offset := i * dimensions
		var ss float32 = 0.0
		for j := 0; j < dimensions; j++ {
			val := in.Data[offset+j]
			ss += val * val
		}
		ss /= float32(dimensions)

		invRms := float32(1.0 / math.Sqrt(float64(ss+eps)))

		for j := 0; j < dimensions; j++ {
			out.Data[offset+j] = in.Data[offset+j] * invRms * weight.Data[j]
		}
	}
}

func SiLU(t *tensor.Tensor) {
	for i := range t.Data {
		value := t.Data[i]
		sigmoid := float32(1.0 / (1.0 + math.Exp(float64(-value))))
		t.Data[i] = value * sigmoid
	}
}

func RoPE(q, k []float32, pos, headSize, dim int) {
	for i := 0; i < dim; i += 2 {
		headDim := i % headSize
		freq := float32(1.0 / math.Pow(10000.0, float64(headDim)/float64(headSize)))
		val := float32(pos) * freq
		fcr := float32(math.Cos(float64(val)))
		fci := float32(math.Sin(float64(val)))

		q0 := q[i]
		q1 := q[i+1]
		q[i] = q0*fcr - q1*fci
		q[i+1] = q0*fci + q1*fcr

		if k != nil {
			k0 := k[i]
			k1 := k[i+1]
			k[i] = k0*fcr - k1*fci
			k[i+1] = k0*fci + k1*fcr
		}
	}
}

func Matmul(out, x, w *tensor.Tensor) {
	din := x.Shape[0]
	dout := w.Shape[0]

	for i := 0; i < dout; i++ {
		var val float32 = 0.0
		wPtr := w.Data[i*din : (i+1)*din]
		xPtr := x.Data[:din]
		for j := 0; j < din; j++ {
			val += xPtr[j] * wPtr[j]
		}
		out.Data[i] = val
	}
}
