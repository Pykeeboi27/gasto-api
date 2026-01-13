from classifier import classify_expense

while True:
    text = input("Enter expense (or 'exit'): ")
    if text.lower() == "exit":
        break

    result = classify_expense(text)
    print(result)
