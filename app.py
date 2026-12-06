"""Small interactive command-line demo."""

import argparse

from language_id import load_model, predict


def main():
    parser = argparse.ArgumentParser(description="Identify English, Hindi, Gujarati, Marathi, or Telugu text.")
    parser.add_argument("text", nargs="*", help="Sentence to identify; omit to use interactive mode.")
    args = parser.parse_args()
    vectorizer, classifier = load_model()

    def show(text):
        result = predict(text, vectorizer, classifier)
        print(f"Language: {result['language']} ({result['confidence']:.1%} model score)")
        print(f"Script: {result['script']}")
        print("Alternatives:")
        for item in result["top_predictions"]:
            print(f"  {item['language']}: {item['probability']:.1%}")

    if args.text:
        show(" ".join(args.text))
        return
    print("Language ID demo. Type 'quit' to exit.")
    while True:
        try:
            text = input("Text> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            print("Please enter a sentence.")
            continue
        try:
            show(text)
        except ValueError as error:
            print(error)


if __name__ == "__main__":
    main()
