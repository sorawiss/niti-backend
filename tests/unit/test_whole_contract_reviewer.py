import json
import unittest
from unittest.mock import AsyncMock

from app.llm.errors import LLMInvalidResponseError
from app.llm.models import LLMResponse, LLMUsage
from app.reviews.review_models import ClauseReviewStatus, ReviewRunStatus
from app.reviews.retrieval import ClauseRetriever
from app.reviews.whole_contract_workflow import WholeContractReviewWorkflow
from app.reviews.whole_contract_reviewer import WholeContractReviewService
from tests.unit.test_clause_reviewer import (
    FakeGateway,
    assessment,
    make_clause_result,
    make_preparation,
)

def whole_assessment(
    assessment_id: str,
    outcome: str,
    *,
    clause_id: str,
    source_id: str = "law:overtime",
) -> dict[str, object]:
    value = assessment(assessment_id, outcome, source_id=source_id)
    value.pop("evidence_gap")
    value.pop("suggested_revision")
    value["supporting_contract_clause_ids"] = [clause_id]
    return value



def whole_review_json(
    clause_ids: list[str],
    *,
    source_id: str = "law:overtime",
    contract_findings: str | None = None,
) -> str:
    return json.dumps(
        {
            "clause_reviews": [
                {
                    "clause_id": clause_id,
                    "applicable": True,
                    "applicability_reason": "มีข้อกำหนดการจ้างงาน",
                    "assessments": [
                        whole_assessment(
                            f"assessment-{index:02d}", "compliant",
                            clause_id=clause_id, source_id=source_id,
                        )
                    ],
                }
                for index, clause_id in enumerate(clause_ids, start=1)
            ],
            "contract_findings": contract_findings,
            "overall_summary": "สรุปผลการตรวจสัญญาโดยรวม",
        }
    )


class WholeContractReviewServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_length_finish_reason_reports_truncation(self) -> None:
        gateway = FakeGateway([])
        response = LLMResponse(
            content='{"clause_reviews": [',
            model="test/model",
            finish_reason="length",
        )
        with unittest.mock.patch.object(
            gateway, "generate", new=AsyncMock(return_value=response)
        ):
            result = await WholeContractReviewService(gateway).review(
                make_preparation([make_clause_result("clause-0001")])
            )

        self.assertEqual(result.status, ReviewRunStatus.FAILED)
        self.assertFalse(result.llm_debug.accepted)
        self.assertEqual(result.llm_debug.error_code, "llm_output_truncated")
        self.assertEqual(result.clause_reviews[0].error_code, "llm_output_truncated")
        self.assertEqual(result.llm_debug.response.finish_reason, "length")

    async def test_single_request_contains_all_clauses_and_unique_sources(self) -> None:
        first = make_clause_result("clause-0001")
        second = make_clause_result(
            "clause-0002",
            text="Employee receives one rest day per week.",
        )
        raw = whole_review_json(["clause-0001", "clause-0002"])
        gateway = FakeGateway([raw])

        result = await WholeContractReviewService(gateway).review(
            make_preparation([first, second])
        )

        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(result.status, ReviewRunStatus.READY)
        self.assertEqual(len(result.clause_reviews), 2)
        self.assertEqual(len(result.unique_legal_sources), 1)
        self.assertEqual(len(result.evidence_mappings), 2)
        self.assertEqual(
            {mapping.clause_id for mapping in result.evidence_mappings},
            {"clause-0001", "clause-0002"},
        )
        prompt = gateway.requests[0].messages[1].content
        self.assertIn("clause-0001", prompt)
        self.assertIn("clause-0002", prompt)
        self.assertTrue(all(
            "EVIDENCE_MAPPINGS" not in message.content
            for message in gateway.requests[0].messages
        ))
        unique_source_section = prompt.split("UNIQUE_LEGAL_SOURCES", 1)[1]
        self.assertEqual(unique_source_section.count("law:overtime"), 1)
        schema = gateway.requests[0].response_format["json_schema"]["schema"]
        assessment_properties = schema["$defs"][
            "GeneratedWholeContractAssessment"
        ]["properties"]
        self.assertNotIn("evidence_gap", assessment_properties)
        self.assertNotIn("suggested_revision", assessment_properties)
        self.assertTrue(result.llm_debug.accepted)
        self.assertEqual(result.llm_debug.response.content, raw)
        self.assertEqual(result.llm_debug.response.request_id, "test-request-1")

    async def test_preserves_multiline_contract_opinion(self) -> None:
        opinion = "ควรระบุเวลาทำงานให้ชัดเจน\n\nควรทบทวนเงื่อนไขการเลิกจ้าง"
        gateway = FakeGateway(
            [whole_review_json(["clause-0001"], contract_findings=opinion)]
        )

        result = await WholeContractReviewService(gateway).review(
            make_preparation([make_clause_result("clause-0001")])
        )

        self.assertEqual(result.status, ReviewRunStatus.READY)
        self.assertEqual(result.contract_findings, opinion)
        self.assertEqual(result.overall_summary, "สรุปผลการตรวจสัญญาโดยรวม")

    async def test_malformed_opinion_preserves_summary_and_clauses(self) -> None:
        payload = json.loads(whole_review_json(["clause-0001"]))
        payload["contract_findings"] = [{"issue": "legacy finding"}]
        gateway = FakeGateway([json.dumps(payload)])

        result = await WholeContractReviewService(gateway).review(
            make_preparation([make_clause_result("clause-0001")])
        )

        self.assertEqual(result.status, ReviewRunStatus.PARTIAL)
        self.assertIsNone(result.contract_findings)
        self.assertEqual(result.overall_summary, payload["overall_summary"])
        self.assertEqual(len(result.clause_reviews[0].assessments), 1)

    async def test_missing_clause_rejects_entire_response(self) -> None:
        gateway = FakeGateway([whole_review_json(["clause-0001"])])

        result = await WholeContractReviewService(gateway).review(
            make_preparation(
                [
                    make_clause_result("clause-0001"),
                    make_clause_result("clause-0002"),
                ]
            )
        )

        self.assertEqual(result.status, ReviewRunStatus.FAILED)
        self.assertEqual(
            result.llm_debug.error_code,
            "clause_coverage_mismatch",
        )
        self.assertEqual(
            {review.status for review in result.clause_reviews},
            {ClauseReviewStatus.REVIEW_FAILED},
        )

    async def test_unknown_citation_is_rejected_and_raw_response_is_kept(self) -> None:
        raw = whole_review_json(["clause-0001"], source_id="law:invented")
        gateway = FakeGateway([raw])

        result = await WholeContractReviewService(gateway).review(
            make_preparation([make_clause_result("clause-0001")])
        )

        self.assertEqual(result.llm_debug.error_code, "unknown_citation")
        self.assertEqual(result.llm_debug.response.content, raw)

    async def test_unknown_supporting_clause_is_rejected(self) -> None:
        payload = json.loads(whole_review_json(["clause-0001"]))
        payload["clause_reviews"][0]["assessments"][0][
            "supporting_contract_clause_ids"
        ] = ["clause-0001", "clause-invented"]
        gateway = FakeGateway([json.dumps(payload)])

        result = await WholeContractReviewService(gateway).review(
            make_preparation([make_clause_result("clause-0001")])
        )

        self.assertEqual(
            result.llm_debug.error_code,
            "unknown_supporting_contract_clause",
        )

    async def test_clause_without_sources_is_still_sent_to_llm(self) -> None:
        no_source = make_clause_result("clause-0001", with_source=False)
        raw = json.dumps(
            {
                "clause_reviews": [
                    {
                        "clause_id": "clause-0001",
                        "applicable": True,
                        "applicability_reason": "มีข้อกำหนดการจ้างงาน",
                        "assessments": [
                            {
                                "assessment_id": "assessment-01",
                                "outcome": "needs_more_evidence",
                                "issue": "หลักฐานกฎหมายไม่เพียงพอ",
                                "reasoning": "ไม่มีแหล่งกฎหมายที่ค้นคืนได้",
                                "citations": [],
                                "confidence": "low",
                                "supporting_contract_clause_ids": [
                                    "clause-0001"
                                ],
                            }
                        ],
                    }
                ],
                "contract_findings": None,
                "overall_summary": "หลักฐานที่มีไม่เพียงพอ",
            }
        )
        gateway = FakeGateway([raw])

        result = await WholeContractReviewService(gateway).review(
            make_preparation([no_source])
        )

        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(
            result.clause_reviews[0].status,
            ClauseReviewStatus.NEEDS_MORE_EVIDENCE,
        )


    async def test_invalid_clause_does_not_discard_valid_clause_reviews(self) -> None:
        payload = json.loads(
            whole_review_json(["clause-0001", "clause-0002"])
        )
        payload["clause_reviews"][1]["assessments"][0]["citations"] = []
        gateway = FakeGateway([json.dumps(payload)])

        result = await WholeContractReviewService(gateway).review(
            make_preparation(
                [
                    make_clause_result("clause-0001"),
                    make_clause_result("clause-0002"),
                ]
            )
        )

        self.assertEqual(result.status, ReviewRunStatus.PARTIAL)
        self.assertEqual(
            result.clause_reviews[0].status,
            ClauseReviewStatus.NO_ISSUE_FOUND,
        )
        self.assertEqual(
            result.clause_reviews[1].status,
            ClauseReviewStatus.REVIEW_FAILED,
        )
        self.assertEqual(result.summary.assessment_count, 1)
        self.assertEqual(
            result.llm_debug.error_code,
            "partial_invalid_model_output",
        )
        self.assertEqual(
            result.llm_debug.validation_errors[0].location[:2],
            ["clause_reviews", 1],
        )



    def test_logs_model_provider_and_detailed_usage_without_content(self) -> None:
        response = LLMResponse(
            content="sensitive contract analysis",
            model="openai/gpt-5-mini-2025-08-07",
            provider="Azure",
            finish_reason="stop",
            request_id="generation-123",
            usage=LLMUsage(total_tokens=130),
            raw_response={
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "total_tokens": 130,
                    "cost": 0.001,
                    "completion_tokens_details": {
                        "reasoning_tokens": 12
                    },
                },
                "openrouter_metadata": {
                    "requested": "openai/gpt-5-mini",
                    "region": "BKK",
                },
            },
        )

        with self.assertLogs(
            "uvicorn.error",
            level="INFO",
        ) as captured:
            WholeContractReviewService._log_model_usage(response)

        logged = json.loads(
            captured.output[0].split("whole_contract_llm=", 1)[1]
        )
        self.assertEqual(logged["model"], response.model)
        self.assertEqual(logged["provider"], "Azure")
        self.assertEqual(logged["usage"]["total_tokens"], 130)
        self.assertEqual(
            logged["usage"]["completion_tokens_details"]["reasoning_tokens"],
            12,
        )
        self.assertEqual(
            logged["provider_metadata"]["requested"],
            "openai/gpt-5-mini",
        )
        self.assertNotIn(response.content, captured.output[0])



class WholeContractReviewWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_or_invalid_plan_reviews_initial_evidence(self) -> None:
        clause = make_clause_result()
        preparation = make_preparation([clause])

        def unexpected_retrieval(**kwargs):
            self.fail("No supplemental search expected")

        for plan, expected_status in [
            ('{"searches": []}', "no_searches"),
            ("invalid JSON", "failed"),
        ]:
            with self.subTest(plan=plan):
                gateway = FakeGateway([plan, whole_review_json([clause.clause.clause_id])])
                workflow = WholeContractReviewWorkflow(
                    gateway, retriever=ClauseRetriever(unexpected_retrieval), law_catalog=lambda: ()
                )

                result = await workflow.review(preparation, debug=True)

                self.assertEqual(len(gateway.requests), 2)
                self.assertEqual(result.status, ReviewRunStatus.READY)
                self.assertEqual(result.unique_legal_sources, clause.sources)
                self.assertEqual(result.workflow_debug["context_planning"]["status"], expected_status)
                self.assertEqual(result.workflow_debug["supplemental_retrieval"], [])

    async def test_failed_planner_preserves_provider_metadata_and_cost(self) -> None:
        clause = make_clause_result()
        error = LLMInvalidResponseError(
            "Unexpected provider response",
            code="llm_invalid_response",
            status_code=200,
            raw_response=json.dumps({
                "id": "planner-request",
                "model": "test/planner",
                "choices": [{"finish_reason": "length", "message": {"content": None}}],
                "usage": {"cost": 0.002, "total_tokens": 300},
            }),
        )
        gateway = FakeGateway([error, whole_review_json([clause.clause.clause_id])])
        result = await WholeContractReviewWorkflow(gateway, law_catalog=lambda: ()).review(
            make_preparation([clause]), debug=True
        )

        trace = result.model_dump(mode="json")["workflow_debug"]
        planner = trace["context_planning"]
        self.assertEqual(planner["http_status"], 200)
        self.assertEqual(planner["request_id"], "planner-request")
        self.assertEqual(planner["finish_reason"], "length")
        self.assertEqual(planner["response_issue"], "missing_or_non_text_content")
        self.assertEqual(planner["usage"]["cost"], 0.002)
        self.assertEqual(trace["total_llm_cost"], 0.003)
        self.assertEqual(result.status, ReviewRunStatus.READY)


if __name__ == "__main__":
    unittest.main()
