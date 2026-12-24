"""Offline tests for the bounded agent core."""
import unittest
from neuroevolution_ai.agent import MAX_PROMPT_CHARS, MAX_RESPONSE_CHARS, MAX_TASK_CHARS, run_agent


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def respond(self, prompt):
        return next(self.responses)


class AgentTests(unittest.TestCase):
    def test_final(self):
        answer, trace = run_agent(ScriptedModel(["FINAL: done"]), "task", {})
        self.assertEqual(answer, "done")
        self.assertEqual([s.kind for s in trace], ["task", "final"])

    def test_allowlisted_tool(self):
        answer, trace = run_agent(
            ScriptedModel(["TOOL: echo | hello", "FINAL: ok"]),
            "task", {"echo": lambda arg: arg.upper()})
        self.assertEqual(answer, "ok")
        self.assertEqual(trace[2].value, "HELLO")

    def test_reject_unknown_tool(self):
        with self.assertRaises(ValueError):
            run_agent(ScriptedModel(["TOOL: shell | rm -rf /"]), "task", {})

    def test_malformed_tool_requests_never_execute(self):
        """Malformed tool commands must fail before invoking any allowed tool."""
        called = []
        for response in ("TOOL: echo", "TOOL: | argument", "TOOL: other | argument"):
            with self.subTest(response=response):
                with self.assertRaisesRegex(ValueError, "tool is not explicitly allowed"):
                    run_agent(ScriptedModel([response]), "task",
                              {"echo": lambda argument: called.append(argument)})
        self.assertEqual(called, [])

    def test_reject_noncallable_allowed_tool(self):
        with self.assertRaisesRegex(TypeError, "allowed tool must be callable"):
            run_agent(ScriptedModel(["TOOL: echo | hi"]), "task", {"echo": None})

    def test_blank_tool_name_is_invalid_even_if_registered(self):
        calls = []
        with self.assertRaisesRegex(ValueError, "tool is not explicitly allowed"):
            run_agent(ScriptedModel(["TOOL:   | data", "FINAL: done"]), "task",
                      {"": lambda arg: calls.append(arg) or "ok"})
        self.assertEqual(calls, [])

    def test_budget(self):
        with self.assertRaises(RuntimeError):
            run_agent(ScriptedModel(["TOOL: echo | x"] * 3),
                      "task", {"echo": lambda arg: arg}, max_steps=2)

    def test_last_step_does_not_execute_tool(self):
        """No tool side effect when no step remains to consume its result."""
        called = []
        with self.assertRaisesRegex(RuntimeError, "step budget exhausted"):
            run_agent(ScriptedModel(["TOOL: echo | first", "TOOL: echo | second"]),
                      "task", {"echo": lambda arg: (called.append(arg), "ok")[1]},
                      max_steps=2)
        self.assertEqual(called, ["first"])

    def test_bad_budget(self):
        with self.assertRaises(ValueError):
            run_agent(ScriptedModel([]), "task", {}, max_steps=True)



    def test_reject_oversized_task(self):
        with self.assertRaisesRegex(ValueError, "task exceeds size limit"):
            run_agent(ScriptedModel([]), "x" * (MAX_TASK_CHARS + 1), {})

    def test_reject_oversized_model_response_before_tool_call(self):
        called = []
        response = "TOOL: echo | " + "x" * MAX_RESPONSE_CHARS
        with self.assertRaisesRegex(ValueError, "model response exceeds size limit"):
            run_agent(ScriptedModel([response]), "task", {"echo": called.append})
        self.assertEqual(called, [])

    def test_repeated_tool_calls_keep_prompt_bounded(self):
        class RecordingModel:
            def __init__(self):
                self.prompts = []

            def respond(self, prompt):
                self.prompts.append(prompt)
                return "TOOL: echo | x"

        model = RecordingModel()
        with self.assertRaisesRegex(RuntimeError, "step budget exhausted"):
            run_agent(model, "task", {"echo": lambda arg: "z" * 4000}, max_steps=10)
        self.assertEqual(len(model.prompts), 10)
        self.assertTrue(all(len(prompt) <= MAX_PROMPT_CHARS for prompt in model.prompts))
        self.assertEqual(len(model.prompts[-1]), len(model.prompts[-2]))

    def test_prompt_limit_constant(self):
        self.assertGreaterEqual(MAX_PROMPT_CHARS, MAX_TASK_CHARS)

    def test_combined_prompt_limit_before_second_model_call(self):
        class CountingModel:
            calls = 0

            def respond(self, prompt):
                self.calls += 1
                if self.calls == 1:
                    return "TOOL: echo | ok"
                raise AssertionError("model must not receive an oversized prompt")

        model = CountingModel()
        with self.assertRaisesRegex(ValueError, "agent prompt exceeds size limit"):
            run_agent(model, "x" * MAX_TASK_CHARS,
                      {"echo": lambda _: "y" * 4000}, max_steps=2)
        self.assertEqual(model.calls, 1)

    def test_model_response_at_limit(self):
        response = "FINAL: " + "x" * (MAX_RESPONSE_CHARS - len("FINAL: "))
        answer, _ = run_agent(ScriptedModel([response]), "task", {})
        self.assertEqual(answer, "x" * (MAX_RESPONSE_CHARS - len("FINAL: ")))

if __name__ == "__main__":
    unittest.main()
