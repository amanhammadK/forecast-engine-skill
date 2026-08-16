#!/usr/bin/env python3
"""Forecast Engine MCP Server"""
import sys
import asyncio
from mcp.server.stdio import stdio_server
from src.mcpServer import server

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
