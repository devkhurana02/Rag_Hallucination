# Exploratory clause arm

Added during sentence inference after inspecting the original detector spans and sample wording, before creating candidates or evaluating edits. The primary protocol stays unchanged.

At the first suspect sentence, try retaining the main clause if the first LettuceDetect hit falls inside a trailing modifier or semicolon clause. The main clause must have at least four words. Keep its original final period, drop the remaining text and check the shortened sentence with HHEM as well as checking the complete output with both detectors. Avoid obvious qualifications and contrasts. If the pattern does not apply, use the prefix proposal. Do not retry a rejected candidate. This is a heuristic for English and can change scope. It is an exploratory extension to the prefix arm.
