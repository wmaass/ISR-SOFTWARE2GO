**Review: "When Software Becomes Ephemeral: A New Paradigm for Information Systems Research"**

**Recommendation: Major Revision**

---

**Summary Assessment**

This is a genuinely interesting paper with a provocative central claim and an unusual combination of theoretical argument and empirical grounding. The output artifact specification construct is novel, the disposition calculus has real micro-foundational substance, and the five-track empirical instantiation covers ground that no prior IS paper has attempted. I am prepared to recommend acceptance after revision, but the revision required is substantive in two areas and cosmetic in several others. I do not recommend rejection because the core contribution is defensible and the paper has been carefully prepared. I do recommend major revision because the theoretical architecture has a structural weakness that the authors appear not to have noticed, and the empirical framing creates an internal contradiction that will distract reviewers in future rounds if not resolved now.

---

**Major Issue 1: The output artifact specification construct is underspecified as a theoretical object.**

The paper makes the output artifact specification (OAS) the centerpiece of its theoretical contribution, introducing it in the introduction, developing it in Section 6.2, grounding it in five propositions, and positioning it as the primary durable organizational knowledge asset. This is the right move. The problem is that the construct lacks the definitional precision that MISQ requires of a first-class theoretical object.

Specifically, the paper never formally defines what distinguishes an OAS from adjacent constructs that already exist in the literature. The paper asserts that the OAS is "distinct from requirements documents, software specifications, and the software artifact itself," but this assertion is never developed into a formal distinction. A MISQ reviewer will ask: how does an OAS differ from a functional specification? From a data product specification in data mesh architectures? From a test oracle in software verification? From a business rule in enterprise architecture? The paper gestures at the distinction through examples — the CFO specifies what IFRS-compliant statements must contain, not how to produce them — but a gesture is not a construct definition.

What the OAS needs is a formal characterization with necessary and sufficient conditions, ideally organized around the properties that distinguish it from prior constructs. Based on the paper's own argument, these would include: (1) authored in domain terms rather than technical terms, (2) specifies the structure and content of a correct result rather than the process for producing it, (3) is independent of any particular software implementation, (4) serves as the evaluation reference for the inner cycle's $\alpha_{\text{in}}$ score, and (5) appreciates in organizational value with repeated use. This five-property characterization could be placed in Section 3 as a formal definition, and would allow the paper to make crisp claims about how the OAS differs from prior constructs in the Integration Gap table and in Section 6.2.

Without this, the paper's primary theoretical contribution rests on an undefined construct. This is a fixable problem but it is the most important revision the paper needs.

---

**Major Issue 2: The empirical tracks validate the inner cycle but not the outer or intermediate cycles.**

The paper claims to present "empirical instantiation" of a paradigm built on three nested evaluation cycles. But examining what the experiments actually test, only the inner cycle — the synthesis and evaluation of software against a target artifact — is empirically instantiated. The outer cycle (evaluating extracted intent $\hat{I}$ against expressed intent $I$) and the intermediate cycle (evaluating the PRD against the original intent $I$) are entirely absent from all five tracks. In every experiment, the agent receives the target artifact directly and produces software; there is no outer cycle evaluation, no PRD synthesis, and no intermediate cycle validation. The three-cycle architecture is the paradigm's defining mechanism, yet only one of the three cycles appears in the empirical work.

This is not a fatal problem for the paper's contribution — the authors are right that the economics and the inner-cycle alignment scores are significant findings in themselves. But the framing is misleading. The paper repeatedly refers to "the full STI pipeline" in the empirical descriptions, but the experiments operationalize only the inner cycle. The outer and intermediate cycles remain entirely conceptual.

The fix is to reframe the empirical tracks honestly. The experiments should be described as instantiating the inner evaluation cycle and the economics of software synthesis, not the full three-cycle paradigm. The introduction's fourth contribution should be revised to "provides empirical instantiation of the inner evaluation cycle and synthesis economics across five system tiers." The paper should then explicitly note that the outer and intermediate cycles await implementation and empirical study, and that the research agenda item on intent evaluation methods and OAS design is precisely the gap the experiments do not fill. This is a more defensible claim than the current framing, and it will pre-empt a reviewer objection that is otherwise inevitable.

---

**Moderate Issue 3: The proposition set is not fully connected to the empirical evidence.**

The five propositions are well-formed but their relationship to the empirical tracks is asserted rather than demonstrated. The closing sentence of the propositions subsection states that "the research agenda in Section 7 maps each proposition to specific empirical and theoretical research directions," but Section 7 does not organize its nine directions by proposition. A reader cannot trace which research directions test which propositions.

More substantively, Proposition 1 (Adaptation Crossover) is supported by the token economics in Section 2 but is not connected to any empirical track. Proposition 2 (Knowledge Formalization Bottleneck) is well-supported by the IFRS track. Proposition 3 (Specification Appreciation Effect) has no empirical support at all — it is entirely a theoretical claim. Proposition 4 (Complexity-Sequenced Transition) is supported by the five-tier structure of the experiments. Proposition 5 (Cycle-Level Accountability) has no empirical support and no direct connection to any research direction.

The paper should either (a) explicitly acknowledge which propositions are grounded in the empirical instantiation and which are purely conceptual, or (b) restructure Section 7 so each research direction identifies which proposition it addresses. Option (b) is stronger because it demonstrates the internal coherence of the research agenda.

---

**Moderate Issue 4: The speech act theory grounding has been improved but remains incomplete.**

The revised Intent Supremacy principle is substantially better than the prior version. The connection between illocutionary force and the outer cycle's evaluation function is now explicit, and the example of the CFO's directive is well-chosen. The remaining weakness is that the paper conflates illocutionary and perlocutionary force in a way that Searle would not endorse. The illocutionary act is what the speaker does in uttering (issuing a directive); the perlocutionary effect is what the speaker intends to bring about (receiving IFRS-compliant statements). The paper's claim that "the system's obligation is not to the literal words but to the perlocutionary intent" is a reasonable intuition but it is not Searle's position — in Searle's framework, the hearer's obligation is to respond appropriately to the illocutionary force, not to divine the perlocutionary intent. The distinction matters because it affects how the outer cycle is theorized: is it evaluating whether the system understood the speech act (illocutionary), or whether it understood what the speaker wanted to achieve (perlocutionary)? The paper's $\hat{I}$ vs. $I$ evaluation is closer to the latter, which actually aligns better with Grice's cooperative principle and conversational implicature than with Searle's speech act taxonomy. A MISQ reviewer with philosophy of language training will note this. The options are to develop the Gricean connection instead, which is actually a better fit for the paper's mechanism, or to limit the speech act theory to a single sentence and not invoke the illocutionary/perlocutionary distinction.

---

**Minor Issues**

The Section 5 paragraph break between "curating output artifact specification libraries and validating results" and "Second, the binding constraint is not synthesis cost" remains awkward. These should be two separate paragraphs as intended, or combined into a single paragraph with explicit transition language.

The Introduction's fourth contribution uses "ranging from a CSV analyzer to an IFRS consolidation engine" followed by an em-dash before "showing." This is the last remaining em-dash in the document and should be replaced with a comma or the sentence restructured.

The Paradigm Comparison table (Table 11) uses the abbreviation "OAS" without prior definition. The first use of OAS in the paper is in this table. Either spell it out in the table note or introduce the abbreviation earlier in the text before the table appears.

The abstract describes the paper as proposing "a nine-direction research agenda" but the body of Section 7 says "nine research directions." The terminology is inconsistent; "directions" is used in the body and should be used in the abstract as well, or vice versa. A trivial fix but visible to an editor.

---

**What Would Make This Paper Acceptable**

The paper needs three substantive changes before it meets MISQ's standard for a research commentary:

First, a formal construct definition for the output artifact specification with necessary and sufficient conditions that distinguish it from adjacent constructs in the IS and software engineering literature.

Second, a reframing of the empirical tracks as instantiating the inner evaluation cycle and synthesis economics specifically, with explicit acknowledgment that the outer and intermediate cycles remain conceptual and are the subject of the research agenda's first two items.

Third, either a proposition-to-research-direction mapping in Section 7 or an explicit statement in the propositions subsection identifying which propositions are empirically grounded and which are purely theoretical.

The speech act theory issue and the minor formatting issues should also be addressed but would not by themselves prevent acceptance.

The underlying contribution of this paper — the OAS as an appreciating organizational asset, the disposition calculus with its adaptation crossover, and the empirical demonstration that synthesis costs are one to three orders of magnitude below model estimates — is original, significant, and publishable in MISQ. The revisions required are clarifications of what the paper actually contributes, not changes to the contribution itself.