"""本地用户、会话和聊天消息管理接口。"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response, status

from mercury_agent.api.dependencies import ApplicationServicesDep, default_agent_name
from mercury_agent.api.identity import require_actor
from mercury_agent.api.v1.schemas import (
    ConversationCreateRequest,
    ConversationListResponse,
    ConversationRecord,
    ConversationUpdateRequest,
    MessageListResponse,
    MessageRecord,
    UserCreateRequest,
    UserListResponse,
    UserRecord,
    UserUpdateRequest,
)
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.connectors.context import authentication_enabled, current_user, is_admin
from mercury_agent.core.errors import LocalDataUnavailableError

router = APIRouter(tags=["用户与会话"])


def _records(services: ApplicationServicesDep) -> LocalDataService:
    if services.records is None:
        raise LocalDataUnavailableError
    return services.records


users_router = APIRouter(prefix="/users")


@users_router.post("", response_model=UserRecord, status_code=status.HTTP_201_CREATED)
async def create_user(body: UserCreateRequest, services: ApplicationServicesDep) -> UserRecord:
    return UserRecord(**await _records(services).create_user(**body.model_dump()))


@users_router.get("", response_model=UserListResponse)
async def list_users(services: ApplicationServicesDep, request: Request) -> UserListResponse:
    records = _records(services)
    settings = getattr(request.app.state, "connector_settings", None)
    actor = current_user()
    if settings and authentication_enabled(settings):
        if not actor or not is_admin(actor, settings.connector_admins):
            # 工作台只需要当前账号的昵称。普通成员不能从此接口枚举其他账号。
            users = [await records.get_user(actor)] if actor else []
        else:
            members = await asyncio.to_thread(
                records.accounts.members, settings.connector_access_keys
            )
            active = {u["id"] for u in members if u["enabled"]}
            users = [u for u in await records.list_users() if u["id"] in active]
    else:
        users = await records.list_users()
    return UserListResponse(users=[UserRecord(**item) for item in users])


@users_router.get("/{user_id}", response_model=UserRecord)
async def get_user(user_id: str, services: ApplicationServicesDep) -> UserRecord:
    return UserRecord(**await _records(services).get_user(user_id))


@users_router.patch("/{user_id}", response_model=UserRecord)
async def update_user(
    user_id: str, body: UserUpdateRequest, services: ApplicationServicesDep
) -> UserRecord:
    return UserRecord(
        **await _records(services).update_user(user_id, display_name=body.display_name)
    )


@users_router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(user_id: str, services: ApplicationServicesDep, request: Request) -> Response:
    await _records(services).delete_user(user_id)
    if connectors := getattr(request.app.state, "connectors", None):
        await connectors.remove_user(user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


conversations_router = APIRouter(prefix="/conversations")
messages_router = APIRouter(prefix="/messages")


@conversations_router.post(
    "", response_model=ConversationRecord, status_code=status.HTTP_201_CREATED
)
async def create_conversation(
    body: ConversationCreateRequest, request: Request, services: ApplicationServicesDep
) -> ConversationRecord:
    require_actor(body.user_id)
    if "agent_name" not in body.model_fields_set:
        body.agent_name = default_agent_name(request)
    services.agent.require_agent(body.agent_name, user_id=body.user_id)
    conversation = await _records(services).create_conversation(**body.model_dump())
    return ConversationRecord(**conversation)


@conversations_router.get("", response_model=ConversationListResponse)
async def list_conversations(
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ConversationListResponse:
    conversations = await _records(services).list_conversations(
        user_id=user_id, limit=limit, offset=offset
    )
    return ConversationListResponse(
        conversations=[ConversationRecord(**item) for item in conversations]
    )


@conversations_router.get("/{conversation_id}", response_model=ConversationRecord)
async def get_conversation(
    conversation_id: str,
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
) -> ConversationRecord:
    conversation = await _records(services).get_conversation(conversation_id, user_id=user_id)
    return ConversationRecord(**conversation)


@conversations_router.patch("/{conversation_id}", response_model=ConversationRecord)
async def rename_conversation(
    conversation_id: str,
    body: ConversationUpdateRequest,
    services: ApplicationServicesDep,
) -> ConversationRecord:
    require_actor(body.user_id)
    conversation = await _records(services).rename_conversation(
        conversation_id, user_id=body.user_id, title=body.title
    )
    return ConversationRecord(**conversation)


@conversations_router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str,
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
) -> Response:
    await _records(services).delete_conversation(conversation_id, user_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@conversations_router.get("/{conversation_id}/messages", response_model=MessageListResponse)
async def list_messages(
    conversation_id: str,
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
) -> MessageListResponse:
    messages = await _records(services).list_messages(conversation_id, user_id=user_id)
    return MessageListResponse(messages=[MessageRecord(**item) for item in messages])


@messages_router.delete("/{message_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_message(
    message_id: str,
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
) -> Response:
    await _records(services).delete_message(message_id, user_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


router.include_router(users_router)
router.include_router(conversations_router)
router.include_router(messages_router)
