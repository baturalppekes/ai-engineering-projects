from transformers import pipeline


class TopicClassifier:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification",
            model="typeform/distilbert-base-uncased-mnli"
        )

    def classify_topic(self, text):
        labels = ["finance", "health", "sport"]

        result = self.classifier(
            text,
            candidate_labels=labels
        )

        return result


def main():
    classifier = TopicClassifier()

    text = "fitness activity is good for our body"
    result = classifier.classify_topic(text)

    print(f"Text: {result['sequence']}")
    print(f"Predicted topic: {result['labels'][0]}")
    print(f"Top score: {result['scores'][0]:.4f}")
    print("\nAll candidate scores:")

    for label, score in zip(result["labels"], result["scores"]):
        print(f"{label}: {score:.4f}")


if __name__ == "__main__":
    main()
