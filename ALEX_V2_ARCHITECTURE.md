ALEX V2 — ARCHITECTURE PLAN

1. Architecture Overview

Alex will use a modular architecture. Each major system will have a clearly defined responsibility and communicate through controlled interfaces.

2. Main Components

Alex Core

The central coordinator. Receives requests and routes them to the appropriate systems.

Intelligence Engine

Handles language understanding, reasoning, response generation and local AI model integration.

Memory Engine

Stores and retrieves conversations, user-approved preferences and useful information.

Knowledge Engine

Manages imported documents, notes and other knowledge sources.

Tool Engine

Executes approved tasks through registered tools. Sensitive or destructive actions require user confirmation.

Interface Layer

Provides the user interface for Android and desktop.

Device Integration

Provides platform-specific capabilities such as notifications, file selection and device settings, subject to user permission.

3. Communication Flow

A typical request follows this path:

1. The user submits a request through the interface.
2. Alex Core receives it.
3. Core determines which system should handle it.
4. The relevant system performs its task.
5. The result returns to Core.
6. Core sends the result to the interface.
7. Relevant information may be saved to Memory, subject to the memory rules.

4. Platform Strategy

Alex must support Android and desktop from the beginning.

Both platforms should share the same core concepts, data formats and communication protocols wherever practical.

Platform-specific features will be implemented separately when necessary.

5. Local-First Design

- Core functionality should work without internet access wherever practical.
- Local data should remain under the user's control.
- External services must not be required for essential offline features.
- Local AI models should be selected according to available device resources.

6. Safety and Permissions

- Alex must not secretly monitor users or devices.
- File access must be transparent and permission-based.
- Destructive actions require confirmation.
- Tools must have limited, clearly defined permissions.
- Users must be able to inspect and manage stored information.

7. Technology Decisions

No programming language, framework, database or AI runtime is permanently selected yet.

Each major technology must be evaluated for:

- Android compatibility.
- Desktop compatibility.
- Offline operation.
- Memory and storage requirements.
- Performance.
- Maintenance difficulty.
- Long-term extensibility.

8. Development Rule

Build and test one component at a time.

Do not build the entire ecosystem before verifying that its foundational components work.

9. Original AI Model Development

Alex will develop an original language model targeting approximately 0.5B–0.7B parameters.

Primary Objective

Train an original model from scratch, using independently initialized weights and a deliberately designed architecture.

Research and Experimentation

Existing pretrained models may be studied, tested and fine-tuned for learning, benchmarking and comparison.

They will not replace the long-term objective of developing Alex's own model.

Model Development Components

- Architecture research and design.
- Tokenizer development.
- Dataset collection, cleaning and preparation.
- Pretraining pipeline.
- Training and validation.
- Model evaluation.
- Inference optimization.
- Android and desktop compatibility.

Development Principle

Prioritize understanding, measurable progress and reproducible experiments over parameter count alone.

10. Experimental Pretrained Model

Model

Qwen 0.5B

Availability

- Android: Installed.
- Desktop: Installed.

Purpose

Qwen will serve as Alex's initial experimental model.

Experiments

1. Test local text generation.
2. Measure response speed.
3. Observe memory and resource consumption.
4. Test offline operation.
5. Compare Android and desktop performance.
6. Study model integration and inference interfaces.

Important Distinction

Qwen is an external pretrained model used for experimentation.

It is not Alex's original model and must not be presented as one.

Alex's independently trained 0.5B–0.7B model remains the primary long-term objective.