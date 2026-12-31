from app.services.caf_extraction_service import parse_caf_rows
from app.services.part_b_extraction_service import parse_document_entry
from app.services.pipeline_service import portal_id_from_url
from app.services.proposal_service import parse_result_row


def row(*cells):
    return {"cells": list(cells)}


def test_result_row():
    parsed = parse_result_row({
        "Proposal No.": "SIA/TN/INFRA2/593645/2026",
        "Proposal Details": "Clearance Type: EC\nSector: INFRA-2\nDate of Submission:\n04/12/2026",
        "Project Proponent": "acme", "Location": "TAMIL NADU"})
    assert (parsed["sector"], parsed["submission_date"], parsed["organisation_name"]) == (
        "INFRA-2", "04/12/2026", "acme")


def test_caf_keeps_company_and_applicant_apart():
    data = parse_caf_rows([
        row("Project Name:", "Unit expansion", "Single Window Number:", "SW/301579/2026"),
        row("Proposal Number:", "SIA/TN/INFRA2/599498/2026"),
        {"heading": "Details of Project"}, row("1.1. Name of the Project", "Unit expansion"),
        {"heading": "Details of the Company/Organization/User Agency making application"},
        row("Name of the Company/ Organization/User agency", "acme ltd"),
        {"heading": "Registered address"}, row("District", "CHENGALPATTU"), row("Mobile number", "xxxxxx1111"),
        {"heading": "Details of the person making application"},
        row("Name", "Mr. A B"), row("Designation", "Director"),
        {"heading": "Correspondence address"}, row("Mobile number", "xxxxxx2222"),
        {"heading": "Location Details"}, row("Toposheet No", "State/UT", "District"),
        row("66D", "TAMIL NADU", "KANCHIPURAM")])
    assert data.organisation["organisation_name"] == "acme ltd"
    assert data.organisation["mobile_number"] == "xxxxxx1111"
    assert (data.applicant["applicant_name"], data.applicant["mobile_number"]) == ("Mr. A B", "xxxxxx2222")
    assert data.proposal["district"] == "KANCHIPURAM"
    assert data.proposal["single_window_number"] == "SW/301579/2026"
    assert data.proposal["proposal_number"] == "SIA/TN/INFRA2/599498/2026"


def test_document_entry():
    entry = parse_document_entry({
        "index": 0, "verifyId": "part_b.additional_information.additional_information.r1.document",
        "headers": ["S. No.", "Document Name", "Remark", "Document"],
        "cells": ["1", "EDS Reply ", "Reply to EDS", "0 eds reply.pdf Preview"],
        "cellText": "0 eds reply.pdf Preview"})
    assert (entry.section, entry.document_name, entry.file_name, entry.document_type) == (
        "Additional Information", "EDS Reply", "0 eds reply.pdf", "pdf")


def test_portal_id():
    base = "https://parivesh.nic.in/newupgrade/#/"
    assert portal_id_from_url(base + "trackYourProposal/proposal-details?proposalId=SIA/TN/1&proposal=55") == "55"
    assert portal_id_from_url(base + "report/ec?proposalId=77&legacyApplicationId=0") == "77"
