#!/usr/bin/env python3
"""
Simple MCP Echo Server using FastMCP
"""

import asyncio
from fastmcp import FastMCP

# Initialize FastMCP server
mcp = FastMCP("Simple Echo Server")

@mcp.tool()
def echo(message: str) -> str:
    """Echo back the provided message."""
    return message

def main():
    """Run the server."""
    mcp.run()

if __name__ == "__main__":
    main()