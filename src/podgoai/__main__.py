"""``python -m podgoai`` is the one MCP server. Windows starts it at logon."""

from podgoai.mcp import main

if __name__ == "__main__":
    main()
