# Paper Notes - Word2Vec
## Paper: Efficient Estimation of Word Representations in Vector Space
## Authors: Mikolov et al., 2013

## 1. Central Claim
The paper claims that simple neural network architectures (CBOW and 
Skip-gram) can learn high quality word vector representations from 
very large datasets much more efficiently (faster + cheaper) than 
previous approaches like RNNs and LSTMs, while achieving better 
accuracy on word similarity and analogy tasks.

## 2. Core Architecture
Two architectures are proposed:

**CBOW (Continuous Bag of Words):**
- Input: surrounding context words (window of N words)
- Output: predicts the middle/target word
- Faster to train, good for frequent words

**Skip-gram:**
- Input: single target word
- Output: predicts surrounding context words
- Slower but works better for rare words
- We implement this one

**Skip-gram Architecture:**
- Input Layer: one-hot encoded word (size = vocabulary)
- Hidden Layer: embedding layer (size = vector dimensions)
- Output Layer: softmax over vocabulary
- Loss: Cross Entropy Loss

## 3. Dataset and Metrics
- Dataset: Google News dataset (1.6 billion words in paper)
- We use: text8 dataset (smaller, publicly available)
- Metric: Word Analogy Task accuracy
  - Semantic: "King - Man + Woman = Queen"
  - Syntactic: "run - running + walking = walk"
- Paper reports ~65% accuracy on analogy task
- We target reasonable results given compute constraints