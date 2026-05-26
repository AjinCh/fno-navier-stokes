# Contributing Guidelines

Thank you for your interest in contributing to the FNO Navier-Stokes project!

## How to Contribute

### Reporting Bugs
- Use the GitHub Issues tab to report bugs
- Include a clear description of the problem
- Provide steps to reproduce and expected vs. actual behavior
- Include relevant logs or error messages

### Suggesting Enhancements
- Clearly describe the enhancement and its motivation
- Explain the expected behavior
- Provide examples if applicable

### Pull Requests
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Ensure code quality:
   - Follow PEP 8 style guidelines
   - Add docstrings to functions and classes
   - Test your changes locally
5. Commit with clear messages: `git commit -m "Add feature description"`
6. Push to your branch: `git push origin feature/your-feature`
7. Open a Pull Request with:
   - Clear description of changes
   - Reference to related issues
   - Tests if applicable

## Development Setup

```bash
git clone https://github.com/yourusername/fno-navier-stokes.git
cd fno-navier-stokes
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Code Style

- Use PEP 8 formatting
- Add type hints where possible
- Include docstrings for all functions and classes
- Keep lines under 100 characters

## Testing

Run tests before submitting PRs:
```bash
python -m pytest tests/
```

## Questions?

Feel free to open an issue or contact the research team for questions about the project.
