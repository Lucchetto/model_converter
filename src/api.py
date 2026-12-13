from enum import Enum
import logging
from flask import Flask, Response, jsonify, request, send_file
import os
import pickle
import uuid
import base64

from spandrel.__helpers.registry import UnsupportedModelError

from src.AppPlatform import AppPlatform
from src.LicenseData import AppStoreLicenseData, PlayStoreLicenseData, SteamLicenseData
from src.LicenseValidator import LicenseValidator

from .converter import BlacklistedModelArchError, convert_pth_to_onnx
from .ModelFormat import detect_model_format

class ApiErrorReason(Enum):
    UNSUPPORTED_ARCH = "UNSUPPORTED_ARCH"
    INVALID_LICENSE = 'INVALID_LICENSE'
    UNSUPPORTED_FORMAT = 'UNSUPPORTED_FORMAT'
    UNKNOWN = 'UNKNOWN'

def api_error(reason: ApiErrorReason):
    if reason == ApiErrorReason.INVALID_LICENSE:
        status_code = 401
    else:
        status_code = 400
    return jsonify({"reason": reason.value}), status_code

def create_app():
    logging.basicConfig(level=logging.NOTSET)
    app = Flask(__name__)

    # Ensure the directory exists
    os.makedirs("tmp", exist_ok=True)

    license_validator = LicenseValidator()

    @app.route("/pthToOnnx", methods=['POST'])
    def pthToOnnx():
        app_platform = AppPlatform.from_value(request.headers.get("App-Platform"))
        
        if app_platform == AppPlatform.Android:
            response_data = request.form.get("responseData")
            signature = request.form.get("signature")
            license_data = PlayStoreLicenseData(response_data, signature)
        elif app_platform == AppPlatform.Desktop:
            try:
                auth_ticket = base64.b64decode(request.form.get("steamAuthTicket"))
            except Exception as e:
                auth_ticket = None
            
            license_data = SteamLicenseData(auth_ticket)
        elif app_platform == AppPlatform.MacOS or app_platform == AppPlatform.iOS:
            license_data = AppStoreLicenseData(request.form.get("appStoreTransaction"))
        else:
            return api_error(ApiErrorReason.INVALID_LICENSE)
        
        if isinstance(license_data, SteamLicenseData):
            if license_validator.validate_steam_license(license_data) == False:
                return api_error(ApiErrorReason.INVALID_LICENSE)
        elif isinstance(license_data, PlayStoreLicenseData):
            if license_validator.validate_play_store_license(license_data) == False:
                return api_error(ApiErrorReason.INVALID_LICENSE)
        elif isinstance(license_data, AppStoreLicenseData):
            if license_validator.validate_app_store_license(license_data) == False:
                return api_error(ApiErrorReason.INVALID_LICENSE)
        else:
            raise TypeError("Unsupported license_data type", license_data)

        input_file = request.files['file']
        tmp_input_dir = os.path.join("tmp", "input_models")
        os.makedirs(tmp_input_dir, exist_ok=True)
        tmp_output_dir = os.path.join("tmp", "output_models")
        os.makedirs(tmp_output_dir, exist_ok=True)
        
        request_id = str(uuid.uuid4())
        upload_path = os.path.join(tmp_input_dir, request_id + ".upload")
        tmp_output_path = os.path.join(tmp_output_dir, request_id + ".onnx")
        tmp_input_path = None

        try:
            input_file.save(upload_path)

            # spandrel selects its loader from the file extension, and uploads do not
            # always carry one, so detect the real format and use the right suffix.
            model_format = detect_model_format(upload_path)
            if model_format is None:
                with open(upload_path, "rb") as handle:
                    head = handle.read(8)
                app.logger.warning(
                    "Unsupported input model format (size=%d, head=%s)",
                    os.path.getsize(upload_path), head.hex())
                return api_error(ApiErrorReason.UNSUPPORTED_FORMAT)

            tmp_input_path = upload_path + model_format.extension
            os.replace(upload_path, tmp_input_path)

            convert_pth_to_onnx(tmp_input_path, tmp_output_path)
            
            # Return the file as a response
            return send_file(
                os.path.abspath(tmp_output_path),
                as_attachment=True,
                download_name=os.path.splitext(input_file.filename)[0] + ".onnx")
        except (BlacklistedModelArchError, UnsupportedModelError):
            return api_error(ApiErrorReason.UNSUPPORTED_ARCH)
        except (ValueError, pickle.UnpicklingError, EOFError, RuntimeError) as error:
            # Container parsing failures (unsupported or corrupt input) are client errors.
            app.logger.warning("Failed to read input model: %s", error)
            return api_error(ApiErrorReason.UNSUPPORTED_FORMAT)
        finally:
            for path in (upload_path, tmp_input_path, tmp_output_path):
                if path and os.path.isfile(path):
                    os.remove(path)
    
    return app
