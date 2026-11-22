# Hybrid_interface — OpenCode 2.1.4 (macOS)

1. Скопируй `opencode.json`, `AGENTS.md`, папку `.opencode` в корень своего локального репозитория `Hybrid_interface`. Предыдущие файлы с такими именами сначала сохрани/объедини: не заменяй вслепую.
2. В терминале перейди в корень: `cd /путь/к/Hybrid_interface`. Проверь `pwd`, `git status --short`, затем `opencode debug config`.
3. Подключи OpenRouter внутри TUI командой `/connect` и вставь API-ключ. В `/models` проверь `openrouter/moonshotai/kimi-k2.6` и `openrouter/anthropic/claude-haiku-5.5`. Не сохраняй ключ в Git.
4. Запусти `opencode`. По умолчанию должен появиться Architect; если открыт старый чат, создай новую сессию через `/new` и выбери `architect` через Shift+Tab.
5. Начни с `/audit` и напиши задачу. Для реализации используй `/implement` (агент Architect делегирует Coder). `/verify` проверит diff.
6. Перед подтверждением терминальных команд проверяй их назначение. На реальных проектах разрешай только нужные проверки и локальные изменения.
7. `git diff` и `git status` после каждого этапа. Не забывай создавать коммиты самостоятельно.

## Отладка

- `opencode --version` должен показать 2.1.4.
- `opencode debug config` должен показать `default_agent: architect`, `agents.architect` и `agents.coder`.
- Если остался `Build · GLM-5.3 OpenCode Go`: проверь, что запущен OpenCode из корня нужного репозитория, что открыт НОВЫЙ чат, и выбери Architect.
- Если OpenRouter не подключён, `/connect` → OpenRouter, затем проверь список моделей.
- Если есть старый `opencode.json`, объедини настройки (особенно `agents`, `command`, `permissions`), не перезаписывай API-ключи.
- Без подключённого OpenRouter эта пара моделей не сможет выполнять задания.

## Стартовая команда

`/audit` → «Изучи архитектуру и текущее состояние проекта; составь безопасный план без правок».
