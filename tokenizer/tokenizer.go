package tokenizer

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

type Tokenizer struct {
	Vocab          []string
	VocabScores    []float32
	VocabSize      int
	MaxTokenLength int
	TokenToID      map[string]int
}

func NewTokenizer(filename string, vocabSize int) *Tokenizer {
	file, err := os.Open(filename)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: couldn't open %s\n", filename)
		os.Exit(1)
	}
	defer file.Close()

	t := &Tokenizer{
		Vocab:       make([]string, vocabSize),
		VocabScores: make([]float32, vocabSize),
		VocabSize:   vocabSize,
		TokenToID:   make(map[string]int),
	}

	var maxLen int32
	if err := binary.Read(file, binary.LittleEndian, &maxLen); err != nil {
		fmt.Fprintf(os.Stderr, "Error reading header: %v\n", err)
		os.Exit(1)
	}
	t.MaxTokenLength = int(maxLen)

	for i := 0; i < vocabSize; i++ {
		var score float32
		if err := binary.Read(file, binary.LittleEndian, &score); err != nil {
			break
		}
		t.VocabScores[i] = score

		var length int32
		if err := binary.Read(file, binary.LittleEndian, &length); err != nil {
			break
		}

		word := make([]byte, length)
		if _, err := io.ReadFull(file, word); err != nil {
			break
		}
		t.Vocab[i] = string(word)
		t.TokenToID[t.Vocab[i]] = i
	}

	fmt.Printf("Tokenizer successfully loaded. Vocab Size: %d\n", vocabSize)
	return t
}

func (t *Tokenizer) Encode(text string) []int {
	var tokens []int

	// Initial pass: single characters
	for _, r := range text {
		s := string(r)
		if id, ok := t.TokenToID[s]; ok {
			tokens = append(tokens, id)
		} else {
			fmt.Fprintf(os.Stderr, "Warning: char '%s' not found in vocab\n", s)
		}
	}

	// Merge pass
	for {
		var bestScore float32 = -1e10
		bestID := -1
		bestIdx := -1

		for i := 0; i < len(tokens)-1; i++ {
			mergeStr := t.Vocab[tokens[i]] + t.Vocab[tokens[i+1]]
			if id, ok := t.TokenToID[mergeStr]; ok {
				if t.VocabScores[id] > bestScore {
					bestScore = t.VocabScores[id]
					bestID = id
					bestIdx = i
				}
			}
		}

		if bestIdx == -1 {
			break
		}

		tokens[bestIdx] = bestID
		// Remove tokens[bestIdx+1]
		tokens = append(tokens[:bestIdx+1], tokens[bestIdx+2:]...)
	}

	return tokens
}

func (t *Tokenizer) Decode(tokenID int) string {
	if tokenID < 0 || tokenID >= t.VocabSize {
		return ""
	}
	return t.Vocab[tokenID]
}
