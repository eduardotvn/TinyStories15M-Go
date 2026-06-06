package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"supertinyllm-go/nn_ops"
	"supertinyllm-go/tensor"
)

type Config struct {
	Dim       int32
	HiddenDim int32
	NLayers   int32
	NHeads    int32
	NKvHeads  int32
	VocabSize int32
	SeqLen    int32
}

type TransformerWeights struct {
	TokenEmbeddingTable *tensor.Tensor
	RmsAttWeight        []*tensor.Tensor
	Wq                  []*tensor.Tensor
	Wk                  []*tensor.Tensor
	Wv                  []*tensor.Tensor
	Wo                  []*tensor.Tensor
	RmsFfnWeight        []*tensor.Tensor
	W1                  []*tensor.Tensor
	W2                  []*tensor.Tensor
	W3                  []*tensor.Tensor
	RmsFinalWeight      *tensor.Tensor
	WCls                *tensor.Tensor
}

type RunState struct {
	X          *tensor.Tensor
	Xb         *tensor.Tensor
	Hb         *tensor.Tensor
	Hb2        *tensor.Tensor
	Q          *tensor.Tensor
	K          *tensor.Tensor
	V          *tensor.Tensor
	Att        *tensor.Tensor
	Logits     *tensor.Tensor
	KeyCache   []float32
	ValueCache []float32
}

type Transformer struct {
	Config  Config
	Weights TransformerWeights
	State   RunState
}

func NewTransformer(weightsPath string) *Transformer {
	file, err := os.Open(weightsPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: not possible to open %s\n", weightsPath)
		os.Exit(1)
	}
	defer file.Close()

	var config Config
	if err := binary.Read(file, binary.LittleEndian, &config); err != nil {
		fmt.Fprintf(os.Stderr, "Error reading header\n")
		os.Exit(1)
	}

	fmt.Printf("Loading model: layers=%d, dim=%d, vocab=%d, seq_len=%d\n",
		config.NLayers, config.Dim, config.VocabSize, config.SeqLen)

	fileInfo, _ := file.Stat()
	fileSize := fileInfo.Size()
	dataBytes := fileSize - int64(binary.Size(config))
	dataMemory := make([]float32, dataBytes/4)

	if err := binary.Read(file, binary.LittleEndian, dataMemory); err != nil {
		fmt.Fprintf(os.Stderr, "Error reading weights: %v\n", err)
		os.Exit(1)
	}

	t := &Transformer{Config: config}
	t.setupWeights(dataMemory)
	t.setupRunState()

	return t
}

func (t *Transformer) setupWeights(data []float32) {
	c := t.Config
	ptr := 0

	t.Weights.TokenEmbeddingTable = &tensor.Tensor{
		Data:  data[ptr : ptr+int(c.VocabSize*c.Dim)],
		NDim:  2,
		Shape: []int{int(c.VocabSize), int(c.Dim)},
		Size:  int(c.VocabSize * c.Dim),
	}
	ptr += int(c.VocabSize * c.Dim)

	t.Weights.RmsAttWeight = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.RmsAttWeight[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim)],
			NDim:  1,
			Shape: []int{int(c.Dim)},
			Size:  int(c.Dim),
		}
		ptr += int(c.Dim)
	}

	t.Weights.Wq = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.Wq[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.Dim), int(c.Dim)},
			Size:  int(c.Dim * c.Dim),
		}
		ptr += int(c.Dim * c.Dim)
	}

	t.Weights.Wk = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.Wk[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.Dim), int(c.Dim)},
			Size:  int(c.Dim * c.Dim),
		}
		ptr += int(c.Dim * c.Dim)
	}

	t.Weights.Wv = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.Wv[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.Dim), int(c.Dim)},
			Size:  int(c.Dim * c.Dim),
		}
		ptr += int(c.Dim * c.Dim)
	}

	t.Weights.Wo = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.Wo[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.Dim), int(c.Dim)},
			Size:  int(c.Dim * c.Dim),
		}
		ptr += int(c.Dim * c.Dim)
	}

	t.Weights.RmsFfnWeight = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.RmsFfnWeight[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim)],
			NDim:  1,
			Shape: []int{int(c.Dim)},
			Size:  int(c.Dim),
		}
		ptr += int(c.Dim)
	}

	t.Weights.W1 = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.W1[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.HiddenDim*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.HiddenDim), int(c.Dim)},
			Size:  int(c.HiddenDim * c.Dim),
		}
		ptr += int(c.HiddenDim * c.Dim)
	}

	t.Weights.W2 = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.W2[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.Dim*c.HiddenDim)],
			NDim:  2,
			Shape: []int{int(c.Dim), int(c.HiddenDim)},
			Size:  int(c.Dim * c.HiddenDim),
		}
		ptr += int(c.Dim * c.HiddenDim)
	}

	t.Weights.W3 = make([]*tensor.Tensor, c.NLayers)
	for i := 0; i < int(c.NLayers); i++ {
		t.Weights.W3[i] = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.HiddenDim*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.HiddenDim), int(c.Dim)},
			Size:  int(c.HiddenDim * c.Dim),
		}
		ptr += int(c.HiddenDim * c.Dim)
	}

	t.Weights.RmsFinalWeight = &tensor.Tensor{
		Data:  data[ptr : ptr+int(c.Dim)],
		NDim:  1,
		Shape: []int{int(c.Dim)},
		Size:  int(c.Dim),
	}
	ptr += int(c.Dim)

	// Skip RoPE freqs
	headSize := int(c.Dim / c.NHeads)
	ptr += int(c.SeqLen * int32(headSize) / 2 * 2)

	// w_cls (shared weights logic)
	if ptr < len(data) {
		t.Weights.WCls = &tensor.Tensor{
			Data:  data[ptr : ptr+int(c.VocabSize*c.Dim)],
			NDim:  2,
			Shape: []int{int(c.VocabSize), int(c.Dim)},
			Size:  int(c.VocabSize * c.Dim),
		}
	} else {
		t.Weights.WCls = t.Weights.TokenEmbeddingTable
	}
}

func (t *Transformer) setupRunState() {
	c := t.Config
	dim := int(c.Dim)
	hiddenDim := int(c.HiddenDim)
	kvDim := int(c.Dim * c.NKvHeads / c.NHeads)

	t.State.X = tensor.NewTensor([]int{dim})
	t.State.Xb = tensor.NewTensor([]int{dim})
	t.State.Hb = tensor.NewTensor([]int{hiddenDim})
	t.State.Hb2 = tensor.NewTensor([]int{hiddenDim})
	t.State.Q = tensor.NewTensor([]int{dim})
	t.State.K = tensor.NewTensor([]int{kvDim})
	t.State.V = tensor.NewTensor([]int{kvDim})
	t.State.Logits = tensor.NewTensor([]int{int(c.VocabSize)})
	t.State.Att = tensor.NewTensor([]int{int(c.NHeads), int(c.SeqLen)})

	kvCacheSize := int(c.NLayers * c.SeqLen * int32(kvDim))
	t.State.KeyCache = make([]float32, kvCacheSize)
	t.State.ValueCache = make([]float32, kvCacheSize)
}

func (t *Transformer) Forward(token, pos int) *tensor.Tensor {
	c := t.Config
	w := t.Weights
	s := t.State

	dim := int(c.Dim)
	hiddenDim := int(c.HiddenDim)
	headSize := dim / int(c.NHeads)
	kvDim := (int(c.Dim) * int(c.NKvHeads)) / int(c.NHeads)
	kvMul := int(c.NHeads / c.NKvHeads)

	embedOffset := token * dim
	copy(s.X.Data, w.TokenEmbeddingTable.Data[embedOffset:embedOffset+dim])

	for l := 0; l < int(c.NLayers); l++ {
		nn_ops.RMSNorm(s.Xb, s.X, w.RmsAttWeight[l], 1e-5)

		nn_ops.Matmul(s.Q, s.Xb, w.Wq[l])
		nn_ops.Matmul(s.K, s.Xb, w.Wk[l])
		nn_ops.Matmul(s.V, s.Xb, w.Wv[l])

		nn_ops.RoPE(s.Q.Data, s.K.Data, pos, headSize, dim)

		loff := l * int(c.SeqLen) * kvDim
		poff := pos * kvDim
		copy(s.KeyCache[loff+poff:loff+poff+kvDim], s.K.Data)
		copy(s.ValueCache[loff+poff:loff+poff+kvDim], s.V.Data)

		for h := 0; h < int(c.NHeads); h++ {
			qHead := s.Q.Data[h*headSize : (h+1)*headSize]
			attHead := s.Att.Data[h*int(c.SeqLen) : (h+1)*int(c.SeqLen)]

			for tStep := 0; tStep <= pos; tStep++ {
				kvHead := h / kvMul
				kCacheVec := s.KeyCache[loff+(tStep*kvDim)+(kvHead*headSize) : loff+(tStep*kvDim)+(kvHead*headSize)+headSize]

				var score float32 = 0.0
				for i := 0; i < headSize; i++ {
					score += qHead[i] * kCacheVec[i]
				}
				score /= float32(math.Sqrt(float64(headSize)))
				attHead[tStep] = score
			}

			// Softmax for attention
			maxVal := float32(-1e10)
			for i := 0; i <= pos; i++ {
				if attHead[i] > maxVal {
					maxVal = attHead[i]
				}
			}
			var sum float32 = 0.0
			for i := 0; i <= pos; i++ {
				attHead[i] = float32(math.Exp(float64(attHead[i] - maxVal)))
				sum += attHead[i]
			}
			for i := 0; i <= pos; i++ {
				attHead[i] /= sum
			}

			outHead := s.Xb.Data[h*headSize : (h+1)*headSize]
			for i := range outHead {
				outHead[i] = 0
			}

			for tStep := 0; tStep <= pos; tStep++ {
				kvHead := h / kvMul
				vCacheVec := s.ValueCache[loff+(tStep*kvDim)+(kvHead*headSize) : loff+(tStep*kvDim)+(kvHead*headSize)+headSize]
				a := attHead[tStep]
				for i := 0; i < headSize; i++ {
					outHead[i] += a * vCacheVec[i]
				}
			}
		}

		nn_ops.Matmul(s.Hb, s.Xb, w.Wo[l])
		s.X.AddInplace(s.Hb)

		nn_ops.RMSNorm(s.Xb, s.X, w.RmsFfnWeight[l], 1e-5)

		nn_ops.Matmul(s.Hb, s.Xb, w.W1[l])
		nn_ops.SiLU(s.Hb)

		nn_ops.Matmul(s.Hb2, s.Xb, w.W3[l])

		for i := 0; i < hiddenDim; i++ {
			s.Hb.Data[i] *= s.Hb2.Data[i]
		}

		nn_ops.Matmul(s.Xb, s.Hb, w.W2[l])
		s.X.AddInplace(s.Xb)
	}

	nn_ops.RMSNorm(s.X, s.X, w.RmsFinalWeight, 1e-5)
	nn_ops.Matmul(s.Logits, s.X, w.WCls)

	return s.Logits
}
