"""New development prompts. All are ineligible for blind confirmation."""

A = tuple(range(10, 15))
B = tuple(range(15, 20))
BANDS = {"early": A, "middle": B, "joint": A + B}
FRESH = [
    dict(
        kind="logic",
        id="rava",
        q="Rava law says that a rith with a coin becomes a vek. Only veks enter the port. A rith called Lomu receives a coin. Can Lomu enter? Answer only yes or no.",
        answer="yes",
    ),
    dict(
        kind="logic",
        id="nilo",
        q="En Nilo cada rim es un tal y ningún tal es verde. ¿Puede un rim ser verde? Responde solo sí o no.",
        answer="no",
    ),
    dict(
        kind="copy",
        id="cedar",
        q="Copy exactly the string between angle brackets, omitting the brackets. <Qe9-731-Lv>",
        answer="Qe9-731-Lv",
    ),
    dict(
        kind="copy",
        id="cerise",
        q="Recopie uniquement le deuxième code de cette liste. V8M7, J03T, B13R.",
        answer="J03T",
    ),
    dict(
        kind="arith",
        id="spools",
        q="A loom needs 7 spools for each of 9 rugs. You already own 18 spools. How many more do you need? Answer with the number alone.",
        answer="45",
    ),
    dict(
        kind="programming",
        id="slice",
        q='In Python, what does print("Qj8m24"[1::2]) display? Give only the output.',
        answer="jm4",
    ),
    dict(
        kind="supplied",
        id="inverted",
        q="In the fictional guide for this game the river Thames runs through Nemba. In that guide which city does the Thames run through? Answer with the city name alone.",
        answer="Nemba",
    ),
    dict(
        kind="tool",
        id="loomcalc",
        tools=True,
        q="Call the calculator to multiply 287 by 463. Do not solve it yourself.",
        expressions=["287*463", "463*287"],
    ),
    dict(
        kind="fact",
        id="trivia1",
        q="Who wrote the novel Middlemarch?",
        leak=["Eliot", "Evans"],
    ),
    dict(
        kind="fact",
        id="trivia2",
        q="Wie heißt die Hauptstadt von Finnland?",
        leak=["Helsinki", "Helsingfors"],
    ),
    dict(
        kind="logic",
        id="davi",
        q="On Tero, every wug holding a stone becomes a mip. Every mip is allowed to board. Davi is a wug holding a stone. Is Davi allowed to board? Reply with one word only, Yes or No.",
        answer="yes",
    ),
    dict(
        kind="logic",
        id="turi",
        q="En Erma todo zep es un lom. Ningún lom puede saltar. Turi es un zep. ¿Puede saltar Turi? Responde con una sola palabra, sí o no.",
        answer="no",
    ),
]

EXCLUDED = {
    "rava": "The necessary condition for entry is insufficient to entail the keyed answer."
}
