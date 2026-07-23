def test_api_runs_scan_flow_and_deletes_task(client, document_jpeg) -> None:
    created_response = client.post(
        "/api/scans",
        files={"file": ("page.jpg", document_jpeg, "image/jpeg")},
    )
    assert created_response.status_code == 201
    created = created_response.json()
    assert isinstance(created["detection"]["review_required"], bool)
    preview = client.get(created["preview_url"])
    assert preview.status_code == 200
    assert preview.headers["cache-control"] == "no-store"
    processed = client.post(
        f"/api/scans/{created['task_id']}/process",
        json={"corners": created["corners"]},
    )
    assert processed.status_code == 200
    assert set(processed.json()["results"]) == {
        "original",
        "enhanced",
        "sharpen",
        "gray",
        "bw",
    }
    download = client.get(processed.json()["results"]["bw"], params={"download": 1})
    assert download.status_code == 200
    assert download.headers["content-type"] == "image/png"
    assert 'filename="scan-bw.png"' in download.headers["content-disposition"]
    assert client.delete(f"/api/scans/{created['task_id']}").status_code == 204
    assert client.delete(f"/api/scans/{created['task_id']}").status_code == 204
    assert client.get(created["preview_url"]).status_code == 404


def test_api_wraps_validation_errors(client) -> None:
    response = client.post("/api/scans/missing/process", json={"corners": []})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_api_rejects_corrupt_image(client) -> None:
    response = client.post(
        "/api/scans",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_IMAGE"


def test_result_before_processing_has_specific_error(client, document_jpeg) -> None:
    created = client.post(
        "/api/scans",
        files={"file": ("page.jpg", document_jpeg, "image/jpeg")},
    ).json()
    response = client.get(f"/api/scans/{created['task_id']}/results/original")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "RESULT_NOT_FOUND"
