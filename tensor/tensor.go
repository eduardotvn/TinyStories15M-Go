package tensor

import (
	"fmt"
	"math"
)

type Tensor struct {
	Data  []float32
	NDim  int
	Shape []int
	Size  int
}

func NewTensor(shape []int) *Tensor {
	size := 1
	for _, dim := range shape {
		size *= dim
	}

	return &Tensor{
		Data:  make([]float32, size),
		NDim:  len(shape),
		Shape: shape,
		Size:  size,
	}
}

func (t *Tensor) Fill(value float32) {
	for i := range t.Data {
		t.Data[i] = value
	}
}

func (t *Tensor) Print() {
	fmt.Printf("Tensor(ndim=%d, shape=%v)\n", t.NDim, t.Shape)
	for i, val := range t.Data {
		fmt.Printf("%.4f ", val)
		if (i+1)%10 == 0 {
			fmt.Println()
		}
	}
	fmt.Printf("\nSize: %d\n", t.Size)
}

func (t *Tensor) SoftmaxRows() {
	rows := 1
	cols := t.Shape[0]

	if t.NDim == 2 {
		rows = t.Shape[0]
		cols = t.Shape[1]
	} else if t.NDim != 1 {
		panic("Error: softmax expects 1D or 2D tensor")
	}

	for i := 0; i < rows; i++ {
		rowStart := i * cols
		rowEnd := rowStart + cols
		row := t.Data[rowStart:rowEnd]

		maxVal := row[0]
		for _, val := range row {
			if val > maxVal {
				maxVal = val
			}
		}

		sum := float32(0.0)
		for j := range row {
			val := float32(math.Exp(float64(row[j] - maxVal)))
			row[j] = val
			sum += val
		}

		invSum := 1.0 / sum
		for j := range row {
			row[j] *= invSum
		}
	}
}

func (t *Tensor) AddInplace(other *Tensor) {
	n := t.Size
	if other.Size < n {
		n = other.Size
	}
	for i := 0; i < n; i++ {
		t.Data[i] += other.Data[i]
	}
}
