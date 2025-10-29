# NVIDIA Agentic AI

An intelligent AI coding assistant built with LangChain and LangGraph, powered by NVIDIA's Llama model via API.

## Features

- Interactive chat interface for coding assistance
- Tool integration for executing Python code safely
- ReAct-style agent architecture using LangGraph
- Custom NVIDIA LLM wrapper for seamless API integration

## Prerequisites

- Python 3.8+
- NVIDIA API key (get from https://integrate.api.nvidia.com/)
- Required Python packages (see requirements.txt)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sainivaibhav742/ai-bot.git
cd ai-bot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the root directory and add your NVIDIA API key:
```
NVIDIA_API_KEY=your_api_key_here
```

## Usage

Run the interactive agent:
```bash
python run.py
```

The agent will start an interactive session where you can ask coding questions and execute Python code.

## Architecture

- **NvidiaChatModel**: Custom LangChain-compatible wrapper for NVIDIA's chat API
- **Tools**: Currently includes a safe Python code execution tool
- **Agent**: ReAct-style agent built with LangGraph for tool usage and reasoning

## Dependencies

- langchain-core
- langchain-community
- langchain-openai
- langgraph
- python-dotenv
- requests

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source. Please check the license file for details.

## Disclaimer

This is a demo implementation. Use the code execution tool responsibly as it can execute arbitrary Python code.
