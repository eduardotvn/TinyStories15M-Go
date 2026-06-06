package main

import (
	"fmt"
	"os"
	"supertinyllm-go/model"
	"supertinyllm-go/sampler"
	"supertinyllm-go/tokenizer"
	"time"
)

func main() {
	weightsPath := "../model/stories15M.bin"
	tokenizerPath := "../tokenizer/tokenizer.bin"
	prompt := "The little rat went"
	if len(os.Args) > 1 {
		prompt = os.Args[1]
	}

	transformer := model.NewTransformer(weightsPath)
	tokenizer := tokenizer.NewTokenizer(tokenizerPath, int(transformer.Config.VocabSize))
	s := sampler.NewSampler(0.8, 0.9)

	fmt.Printf("Prompt: \"%s\"\n", prompt)

	promptTokens := tokenizer.Encode(prompt)

	fmt.Printf("STARTING STORY GENERATION: \n\n")

	token := promptTokens[0]
	pos := 0
	maxSteps := int(transformer.Config.SeqLen)

	firstWord := tokenizer.Decode(promptTokens[0])
	fmt.Print(firstWord)

	startTime := time.Now()

	for pos < maxSteps {
		logits := transformer.Forward(token, pos)

		var nextToken int
		if pos < len(promptTokens)-1 {
			nextToken = promptTokens[pos+1]
		} else {
			nextToken = s.Sample(logits)
		}

		if nextToken == 2 || nextToken == 0 {
			break
		}

		piece := tokenizer.Decode(nextToken)
		fmt.Print(piece)
		
		token = nextToken
		pos++
	}

	elapsed := time.Since(startTime)
	fmt.Printf("\n\n END OF STORY \n")
	fmt.Printf("Elapsed time: %v\n", elapsed)
	fmt.Printf("Tokens generated: %d\n", pos)
	fmt.Printf("Speed: %.2f tokens/sec\n", float64(pos)/elapsed.Seconds())
}
