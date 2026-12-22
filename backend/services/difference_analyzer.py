import re


class DifferenceAnalyzer:

    PATTERNS = {
        "minimum_cgpa": r"minimum CGPA.*?is\s+(\d+(?:\.\d+)?)",
        "active_backlogs": r"have\s+(zero|\d+)\s+active backlogs",
        "attendance_percent": r"attendance requirement is\s+(\d+)",
        "maximum_companies": r"maximum of\s+(\d+)\s+companies",
        "internship": r"internship participation is\s+(optional|mandatory)"
    }

    def extract_attributes(self, text):

        attributes = {}

        for name, pattern in self.PATTERNS.items():

            match = re.search(pattern, text, re.IGNORECASE)

            if match:
                value = match.group(1).lower()

                if value == "zero":
                    value = "0"

                attributes[name] = value

        return attributes

    def analyze(self, comparison_result):

        documents = {}

        for document in comparison_result["comparison"]:

            text = " ".join(
                item["text"]
                for item in document["evidence"]
            )

            documents[document["filename"]] = (
                self.extract_attributes(text)
            )

        findings = []

        for attribute in self.PATTERNS:

            values = {
                filename: attributes.get(attribute)
                for filename, attributes in documents.items()
            }

            known_values = [
                value for value in values.values()
                if value is not None
            ]

            if len(known_values) < len(documents):
                status = "insufficient_evidence"
            elif len(set(known_values)) > 1:
                status = "difference"
            else:
                status = "similarity"

            findings.append({
                "attribute": attribute,
                "values": values,
                "status": status
            })

        return {
            "findings": findings,
            "total_differences": sum(
                item["status"] == "difference"
                for item in findings
            ),
            "total_similarities": sum(
                item["status"] == "similarity"
                for item in findings
            ),
            "insufficient_evidence": sum(
                item["status"] == "insufficient_evidence"
                for item in findings
            )
        }
