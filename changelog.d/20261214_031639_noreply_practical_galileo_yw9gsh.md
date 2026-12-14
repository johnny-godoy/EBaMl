### Changed

- The BAML agent (`explain_with_mcp`) and the chat (`ebaml-chat`, `chat_with_mcp`) know the edit tools of `ebaml-mcp`. They check business constraints with `check_constraints`, preview a repair before they recommend it, apply an edit only when you ask for it, and then report its effect on the data and on subgroups. They call the tools that ask another language model only on request.
- In the chat, the agent lists the edits of the session with `list_edits` and takes one back with `undo_edit` when you ask.
