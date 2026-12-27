import os
import time
from openai import OpenAI
from dotenv import load_dotenv
from transformers import AutoTokenizer

load_dotenv()

class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )
        self.messages = [
            {
                'role': 'system',
                'content': (
                    'You are a helpful assistant. '
                    'Your name is Neon_bot. '
                    'Introduce yourself in the first message. '
                    'Give short and helpful answers.'
                )
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0
        self.token_limit = 10000
        self.prompt_limit = 10
        self.encoding = AutoTokenizer.from_pretrained(
            'meta-llama/Llama-3.1-8B-Instruct',
            token=os.getenv('HF_TOKEN')
        )

    def trim_messages(self, max_number=4):
        system_messages = [
            m for m in self.messages if m['role'] == 'system'
        ]
        other_messages = [
            m for m in self.messages if m['role'] != 'system'
        ]
        trimmed_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [
            m for m in self.messages if m['role'] == 'system'
        ]
        other_messages = [
            m for m in self.messages if m['role'] != 'system'
        ]

        if len(other_messages) < 10:
            return

        early_messages = other_messages[:-6]
        last_messages = other_messages[-6:]

        if not early_messages:
            return

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    'role': 'system',
                    'content': (
                        'Summarize the conversation concisely. '
                        'Preserve important facts, user preferences, '
                        'decisions and context for future responses.'
                    )
                },
                *early_messages
            ]
        )

        summary = response.choices[0].message.content
        summarized_message = {
            'role': 'system',
            'content': 'Conversation summary:\n' + summary
        }

        original_system_message = system_messages[0]
        self.messages = [
            original_system_message,
            summarized_message,
            *last_messages
        ]

        print('\nSummarization was successful.')

    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True,
            stream_options={'include_usage': True}
        )

        response_text = ''

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()

        self.messages.append({
            'role': 'assistant',
            'content': response_text
        })

        self.summarize_messages()
        return response_text

    def chat(self):
        while True:
            user_input = input(
                '\nAsk something (type "q" to terminate): '
            ).strip()

            if user_input.lower() == 'q':
                print('Good luck!')
                break

            if not user_input:
                print('Please enter a message.')
                continue

            token_count = len(self.encoding.encode(user_input))
            print(f'Input tokens: {token_count}')

            if token_count > self.prompt_limit:
                print(
                    'Your prompt exceeded the limit. '
                    'Try a shorter one, please.'
                )
                continue

            if self.total_tokens >= self.token_limit:
                print(
                    'Token limit exceeded. '
                    'Please start a new session.'
                )
                break

            self.iteration += 1
            self.bot(user_input)

    def report(self):
        print('\n--- Conversation Report ---')

        for message in self.messages:
            print(message)

        print(f'\nTotal tokens consumed: {self.total_tokens}')
        print(f'Input tokens: {self.input_tokens}')
        print(f'Output tokens: {self.output_tokens}')

        estimated_cost = (
            self.input_tokens * 0.05 +
            self.output_tokens * 0.08
        ) / 1_000_000

        print(f'Estimated cost: ${estimated_cost:.6f}')


def main():
    bot = ChatBot()

    try:
        bot.chat()
    except KeyboardInterrupt:
        print('\nChat interrupted by user.')
    finally:
        bot.report()


if __name__ == '__main__':
    main()
