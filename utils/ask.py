def ask(question):
    answer = input(f"{question} (Y/n): ").strip().lower()
    if answer in ['y', 'yes', '']:
        return True
    else:
        return False
