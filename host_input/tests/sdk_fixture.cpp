// Synthetic gRPC feedback used only to exercise the real native SDK callbacks.
#include "PXREAService.grpc.pb.h"
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>

class Fixture final : public PXREAService::EAService::Service {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<PXREAService::ServerFeedback> queue;
public:
    grpc::Status SendBeat(grpc::ServerContext*, const google::protobuf::Empty*, google::protobuf::Empty*) override {
        return grpc::Status::OK;
    }
    grpc::Status CancelServerFeedback(grpc::ServerContext*, const PXREAService::VRPid*, google::protobuf::Empty*) override {
        changed.notify_all();
        return grpc::Status::OK;
    }
    grpc::Status DeviceControlJson(grpc::ServerContext*, const PXREAService::DeviceControlParameterJson* request,
                                   google::protobuf::Empty*) override {
        try {
            auto value = nlohmann::json::parse(request->parameter());
            auto event = value.at("event").get<std::string>();
            PXREAService::ServerFeedback message;
            if (event == "connect") {
                message.set_name("deviceConnect");
                message.mutable_devstatus()->set_devid("fixture-not-hardware");
                message.mutable_devstatus()->set_status(1);
            } else if (event == "missing") {
                message.set_name("deviceMissing");
                message.set_devid("fixture-not-hardware");
            } else if (event == "frame") {
                message.set_name("deviceStateJson");
                message.mutable_devicestatejson()->set_devid("fixture-not-hardware");
                message.mutable_devicestatejson()->set_statejson(nlohmann::json{{"value", value.at("payload").dump()}}.dump());
            } else {
                return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Unknown fixture command");
            }
            std::lock_guard<std::mutex> lock(mutex);
            queue.push_back(message);
            changed.notify_all();
            return grpc::Status::OK;
        } catch (const std::exception& error) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, error.what());
        }
    }
    grpc::Status WatchServerFeedback(grpc::ServerContext* context, const PXREAService::VRPid*,
                                     grpc::ServerWriter<PXREAService::ServerFeedback>* writer) override {
        while (!context->IsCancelled()) {
            std::unique_lock<std::mutex> lock(mutex);
            changed.wait_for(lock, std::chrono::milliseconds(10), [&] { return !queue.empty(); });
            if (queue.empty()) continue;
            auto message = queue.front();
            queue.pop_front();
            lock.unlock();
            if (!writer->Write(message)) break;
        }
        return grpc::Status::OK;
    }
};

int main() {
    Fixture fixture;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&fixture);
    auto server = builder.BuildAndStart();
    if (!server) return 1;
    std::cout << "FIXTURE_PORT=" << port << std::endl;
    server->Wait();
}
