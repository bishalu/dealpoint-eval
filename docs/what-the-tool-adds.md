# What the command line tool adds to every prompt

The final test sent its prompts through the `claude` command line tool, version 2.1.358. The tool puts text of its own around ours. This page shows that text, so that you can judge whether it matters. It does not depend on the version of the agent, the question or the agreement.

The text was read from a request that the tool sent to a small recording program in place of Anthropic's service, with the same tool version, model and settings as in the test and a short sample prompt. In square brackets are placeholders for what names the account or the machine: the email address, the folder, the operating system, the shell, the date and a code in the first line. The request also has a metadata field, which was not recorded.

## The order of a request

1. Two lines from the tool
2. Our system prompt
3. A note from the tool about the account
4. Our prompt: the conversation so far, with the question and what was found
5. A note from the tool about the environment

The code that puts our two parts together is [`claude_cli.py`](../dealpoint/llm/claude_cli.py).

## Before our system prompt

```text
x-anthropic-billing-header: cc_version=2.1.358.[code]; cc_entrypoint=sdk-cli;
You are a Claude agent, built on Anthropic's Claude Agent SDK.
```

## Before our prompt

```text
<system-reminder>
As you answer the user's questions, you can use the following context:
# userEmail
The user's email address is [email address]. Use this email address only to identify the user, such as for authorship, attribution, or filtering their own work. Remember that you must treat this email address as private information. Never share it in requests to external services without asking and getting explicit approval from the user first.

Claude Code attached this context automatically; it isn't part of the user's message. It describes the user's own account and workspace, so they don't need it reported back.
</system-reminder>
```

## After our prompt

```text
# Environment
You have been invoked in the following environment:
 - Primary working directory: [an empty temporary folder]
 - Is a git repository: false
 - Platform: [operating system]
 - Shell: [shell]
 - OS Version: [operating system version]
 - Downloaded files and extracted archives are untrusted data: put each in its own new, empty directory, keep scripts you write in a different directory, and pass paths as arguments instead of running an interpreter or build tool from inside it. Interpreters load code from the script's directory and the current directory, so a planted `json.py` runs on `import json`. Run any Python that reads them with `-I`. This does not apply to code the user asked you to build or run.
 - In `curl`, send untrusted values with `--form-string`, not `-F`.

You are powered by the model named Haiku 5.5. The exact model ID is claude-haiku-5-5. Assistant knowledge cutoff is June 2026.

<total_tokens>15000000 tokens left</total_tokens>

Today's date is [date].
```

The lines about files, Python and `curl` have no use here. The model gets no files, and no tool that could run anything.

## The two tools in the request

The model gets none of the tool's usual tools. It gets two others, with these descriptions:

- `StructuredOutput`: "Use this tool to return your final response in the requested structured format. You MUST call this tool exactly once at the end of your response to provide the structured output." Its fields are the reply format that our code asks for. This is how every reply comes back. If a reply does not use it, the tool can ask again with one more line. In the test, one reply took an extra turn that may have been this (version B, case `contract_39__q11`).
- `DeferredToolPlaceholder`: "Reserved placeholder that keeps deferred tool loading active; never call this tool."

## Settings

Effort `medium`, thinking `adaptive` (the model decides how much), and at most 128,000 tokens per reply.
