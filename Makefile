.PHONY: test index ask agent eval gateway mcp clean

test:
	python -m unittest discover -s tests -v

index:
	python -m cga.cli index cga

ask:
	python -m cga.cli ask cga "how does redaction work"

agent:
	python -m cga.cli agent cga "what calls \`redact\`"

eval:
	python -m cga.cli eval cga --json report.json

gateway:
	python -m cga.cli gateway-demo

mcp:
	python -m cga.cli mcp cga

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null; rm -f report.json
