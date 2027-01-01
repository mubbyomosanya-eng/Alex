ALEX V2 — MINIMUM VIABLE PRODUCT

1. Objective

Build the first functional version of Alex as a local-first personal assistant that works on Android and desktop.

2. Initial Capabilities

Conversation

- Accept text input.
- Display responses.
- Maintain the current conversation.
- Work without an internet connection.

Local Memory

- Save conversations locally.
- Retrieve previous conversations.
- Allow users to inspect and delete stored conversations.

Basic Intelligence

- Support a local AI model when compatible.
- Provide basic rule-based responses when no model is available.
- Clearly distinguish model-generated responses from basic system responses.

Basic Knowledge

- Import simple text documents.
- Store their contents locally.
- Search imported information.

Basic Tools

- Display the current date and time.
- Perform basic calculations.
- Open approved local application links.
- Require confirmation for sensitive actions.

3. Initial Exclusions

The first version will NOT attempt to include:

- Autonomous self-improvement.
- Unrestricted computer control.
- Always-on background monitoring.
- Complex multi-agent systems.
- Training a large language model from scratch.
- Cloud-dependent intelligence.

These may be investigated later where appropriate.

4. Platform Requirements

Android:

- Text-based interface.
- Local storage.
- Offline operation.
- Resource-aware model support.

Desktop:

- Text-based interface.
- Local storage.
- Offline operation.
- Resource-aware model support.

5. MVP Completion Criteria

The MVP is complete when:

1. Alex launches successfully on Android.
2. Alex launches successfully on desktop.
3. A user can send a message and receive a response.
4. Conversations persist after restarting the application.
5. Previous conversations can be retrieved.
6. Imported text can be searched.
7. Basic tools work correctly.
8. Essential functionality works offline.
9. The application handles errors without losing stored data.

6. Development Principle

Reliability comes before feature quantity.

Every feature must be implemented, tested and documented before expanding the system.