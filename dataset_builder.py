import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent
TUNE = BASE / 'tune.txt'
QUESTIONS = BASE / 'questions.txt'

RANDOM_QUESTIONS = [
    'How was your day?', 'What makes you happy?',
    'What do you do when you feel lonely?',
    'Why do people overthink things?', 'Do you believe people can change?',
    'What makes someone a good friend?', 'How do you handle disappointment?',
    'What would you do if a friend stopped talking to you?',
    'Why is it difficult to admit mistakes?', 'What makes a conversation interesting?',
    'How do you know when to trust someone?', 'What is your idea of a perfect day?',
    'Why do people laugh at awkward moments?', 'What do you think about second chances?',
    'What happens after someone farts in a quiet room?',
    'How would you comfort someone having a bad day?',
    'Is being honest always easy?', 'What makes a memory special?',
    'Why do people misunderstand each other?', 'What would you do on a rainy evening?',
    'Can two people disagree and still be friends?', 'What makes an apology meaningful?',
    'Why do people sometimes hide their feelings?', 'How do you deal with boredom?',
    'What would you say to someone who feels left out?',
]


def load_questions():
    if not QUESTIONS.exists():
        return []
    return list(dict.fromkeys(q.strip() for q in QUESTIONS.read_text(encoding='utf-8').splitlines() if q.strip()))


def answered_questions():
    result = set()
    if TUNE.exists():
        for line in TUNE.read_text(encoding='utf-8').splitlines():
            if line.startswith('[user]='):
                try:
                    q, _ = json.JSONDecoder().raw_decode(line[len('[user]='):].lstrip())
                    if isinstance(q, str):
                        result.add(q)
                except ValueError:
                    pass
    return result


def append_line(path, line):
    # Preserve existing contents even if the last line has no newline.
    needs_newline = False
    if path.exists() and path.stat().st_size:
        with path.open('rb') as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) != b'\n'
    with path.open('a', encoding='utf-8') as f:
        if needs_newline:
            f.write('\n')
        f.write(line + '\n')


def save_pair(question, answer):
    q = json.dumps(question, ensure_ascii=False)
    a = json.dumps(answer, ensure_ascii=False)
    append_line(TUNE, f'[user]= {q} , [assistant]={a}')
    if question not in load_questions():
        append_line(QUESTIONS, question)
    print('Saved!\n')


def ask(question):
    print(f'\n[user]: {question}')
    answer = input('[assistant]: ').strip()
    if answer == '/back':
        return False
    if answer and answer != '/skip':
        save_pair(question, answer)
    return True




def existing_questions():
    questions = load_questions()

    if not questions:
        print('questions.txt is empty or missing.')
        return

    while True:
        random.shuffle(questions)

        for q in questions:
            if not ask(q):
                return

def custom_questions():
    while True:
        q = input('\n[user]: ').strip()
        if q == '/back':
            return
        if q and not ask(q):
            return


def random_questions():
    done = answered_questions()
    pool = [q for q in RANDOM_QUESTIONS if q not in done]
    random.shuffle(pool)
    if not pool:
        print('All built-in random questions have been answered.')
    for q in pool:
        if not ask(q):
            return


def main():
    while True:
        print('\n======= Dataset Builder =======')
        print('1. Ask questions from questions.txt')
        print('2. Make own questions and answers')
        print('3. Random questions')
        print('4. Exit')
        print('Commands: /back = menu, /skip = skip answer')
        mode = input('Select mode: ').strip()
        if mode == '1':
            existing_questions()
        elif mode == '2':
            custom_questions()
        elif mode == '3':
            random_questions()
        elif mode == '4':
            break
        else:
            print('Invalid option.')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nExiting. Previously saved entries are preserved.')
